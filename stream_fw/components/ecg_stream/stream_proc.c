#include "stream_proc.h"
#include "rf_shadow.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "classifier.h"

static const char LBL[] = "NSVFQ";

static void emit(sp_state_t *s, const sp_event_t *e)
{
    if (s->cb) s->cb(s->ctx, e);
}

static void classify(sp_state_t *s, bs_beat_t *b, float post_s);

static void status_line(sp_state_t *s, uint32_t n)
{
    s->h_last = n;
    sp_event_t h = {.type = 'H', .n = n, .a = (int32_t)lrintf(s->rh.hr_bpm * 10.0f), .b = s->rh.state,
                    .f = s->rh.nrmssd, .g = s->rh.pdiff, .c = s->rh.v_60, .d = s->rh.s_60,
                    .q = s->sq_on && s->sq.bad ? s->sq.reason : 0};
    emit(s, &h);
}

void sp_flush(sp_state_t *s)
{
    // no next R-peak will come (reset, gap, end of record): use the local rhythm for post-RR
    for (int i = 0; i < s->held_n; i++) classify(s, &s->held[i], 0);
    s->held_n = 0;
}

void sp_reset_detector(sp_state_t *s)
{
    sp_flush(s);
    s->rh_n = 0;
    rh_reset(&s->rh);
    sq_reset(&s->sq);  // keeps the QRS reference and the beat shapes: same patient
    s->last_cls_r = 0;
    ef_reset(&s->filt);
    pt_init(&s->pt);
    bs_init(&s->bs);
    s->dc_set = false;
    s->st.resets++;
}

void sp_init(sp_state_t *s, sp_event_cb cb, void *ctx)
{
    memset(s, 0, sizeof *s);
    s->cb = cb;
    s->ctx = ctx;
    rh_init(&s->rh, NULL);
    sq_init(&s->sq, NULL);
    s->sq_on = true;
    s->rf_on = true;  // shadow model on whenever one is built in (rf_available)
    s->rf_last = -1;
    s->relearn_s = SP_RELEARN_S;
    s->last_cls = -1;
    s->conf_floor = SP_CONF_FLOOR;
    s->zero = 2048;
    s->cpm = 600;
    sp_reset_detector(s);
    s->st.resets = 0;
}

// ---------------------------------------------------------------- RR features + classification
// The model was trained with 4 RR features per beat (training/common.py rr_features):
//   pre-RR [s], post-RR [s], pre / local, post / local,   local = mean of the previous 10 pre-RR.
// post-RR needs the NEXT R-peak, so each cut beat waits in s->held until that peak is detected
// (about one RR interval, typically 0.6-1 s, of extra latency).

static float local_mean(const sp_state_t *s, float fallback)
{
    int n = s->pre_n < SP_PRE ? s->pre_n : SP_PRE;
    if (!n) return fallback;
    float sum = 0;
    for (int i = 0; i < n; i++) sum += s->pre_hist[i];
    return sum / n;
}

static void classify(sp_state_t *s, bs_beat_t *b, float post_s)
{
    // signal quality: the beat's window (0.25 s before R to 0.6 s after) touches a bad block, or the signal
    // was bad somewhere since the previous beat
    uint8_t sq = 0;  // RH_SQ_* bits
    if (s->sq_on) {
        uint32_t lo = b->r > SP_SQ_PRE ? b->r - SP_SQ_PRE : 0;
        if (sq_bad_between(&s->sq, lo, b->r + SP_SQ_POST)) sq |= RH_SQ_BEAT;
        if (s->last_cls_r && sq_bad_between(&s->sq, s->last_cls_r, b->r)) sq |= RH_SQ_GAP;
    }

    float pre_s = b->pkt.hdr.rr_ms / 1000.0f;
    // training replaces a missing pre / post RR by the record's median RR; live, the recent mean is the
    // closest thing (first beat after a reset: the other interval, else 0.8 s)
    float fb = pre_s > 0 ? pre_s : post_s > 0 ? post_s : 0.8f;
    float local = local_mean(s, fb);
    if (pre_s <= 0) pre_s = local;
    if (post_s <= 0) post_s = local;
    if (local < 1e-3f) local = 1e-3f;
    float rr[CLS_N_RR] = {pre_s, post_s, pre_s / local, post_s / local};
    // an RR measured across bad signal (e.g. 10 s of lead-off) is not a heart interval: kept out of the local
    // mean, or the next ~10 beats look early and get called V / S (seen on the bench: two false V runs)
    if (!sq) {
        s->pre_hist[s->pre_n++ % SP_PRE] = pre_s;
        if (s->pre_n >= 2 * SP_PRE) s->pre_n -= SP_PRE;  // keeps the ring index valid, count stays >= SP_PRE
    }

    if (s->x_on) {
        sp_event_t x = {.type = 'X', .n = b->r, .beat = b, .rr = rr};
        emit(s, &x);
    }
    float conf = 0;
    int pred = -1;
    const classifier_t *c = classifier_get();
    if (c) {
        pred = c->run(b->pkt.s, rr, &conf);
        if (pred >= 0 && pred < 5) {
            s->st.classified++;
            b->pkt.hdr.label = (uint8_t)pred;
        } else {
            pred = -1;
        }
    }
    // an abnormal call the model is not sure about is shown as unsure, not as an alarm (the class stays on
    // the C line, so the scorers still see what the model said)
    // S and V only: real F calls are mostly low-confidence, so a floor removed them faster than false ones
    // (validation: F Se 0.07 -> 0 at floor 0.50)
    bool unsure = (pred == 1 || pred == 2) && conf < s->conf_floor;
    if (unsure) s->unsure++;
    if (sq & RH_SQ_BEAT) s->noisy++;
    // shadow model: a random forest classifies the same beat; logged next to the C line, never alarms
    s->rf_last = -1;
    if (s->rf_on && rf_available()) {
        float f[RF_FEATURES], rconf = 0;
        rf_features(b->pkt.s, rr, f);
        int rp = rf_predict(f, &rconf);
        s->rf_last = rp;
        int agree = pred >= 0 ? rp == pred : -1;
        if (pred >= 0) {
            s->rf_n++;
            s->rf_agree += agree;
            if (pred == 1 || pred == 2 || pred == 3) {
                s->rf_alarm++;
                s->rf_alarm_agree += agree;
            }
        }
        sp_event_t k = {.type = 'K', .n = b->r, .a = rp, .b = agree, .f = rconf, .pred = (int8_t)pred};
        emit(s, &k);
    }
    s->last_cls_r = b->r;
    s->last_cls = pred;
    s->last_flag = (sq & RH_SQ_BEAT) ? 2 : unsure;
    sp_event_t e = {.type = 'C', .n = b->r, .a = b->pkt.hdr.rr_ms, .b = (sq & RH_SQ_BEAT) ? 2 : unsure, .f = conf,
                    .pred = (int8_t)pred, .beat = b, .rr = rr};
    emit(s, &e);

    // rhythm: one alert line when something starts or ends, a status line every 10 s of stream
    int evs[RH_MAX_EV];
    float vals[RH_MAX_EV];
    int ne = rh_beat(&s->rh, b->r, b->pkt.hdr.rr_ms / 1000.0f, pred, unsure, sq, evs, vals);
    for (int i = 0; i < ne; i++) {
        sp_event_t w = {.type = 'W', .n = b->r, .a = evs[i], .g = vals[i]};
        emit(s, &w);
    }
    if (ne || b->r - s->h_last >= 10u * ES_FS) status_line(s, b->r);
}

// classify every held beat whose next R-peak is known
static void release(sp_state_t *s)
{
    int done = 0;
    for (; done < s->held_n; done++) {
        bs_beat_t *b = &s->held[done];
        uint32_t next = 0;
        int n = s->rh_n < SP_RHIST ? s->rh_n : SP_RHIST;
        for (int i = 0; i < n; i++) {
            uint32_t r = s->rhist[i];
            if (r > b->r + 72 && (!next || r < next)) next = r;  // > 200 ms later: not the same QRS
        }
        if (!next && s->n - b->r < 3 * ES_FS) break;  // wait up to 3 s for the next R-peak
        if (s->sq_on && !sq_decided(&s->sq, b->r + SP_SQ_POST)) break;  // and for the quality of its window
        classify(s, b, next ? (next - b->r) / (float)ES_FS : 0);
    }
    if (done) {
        memmove(&s->held[0], &s->held[done], (s->held_n - done) * sizeof s->held[0]);
        s->held_n -= done;
    }
}

static void sample(sp_state_t *s, float code)
{
    float x = (code - s->zero) / s->cpm;  // mV
    if (!s->dc_set) {
        s->dc0 = x;
        s->dc_set = true;
    }
    float y = ef_process(&s->filt, x - s->dc0);
    sq_block_t blk;
    long ci = lrintf(code);
    if (sq_sample(&s->sq, s->n, (uint16_t)(ci < 0 ? 0 : ci > 4095 ? 4095 : ci), x, y, s->frame_lo, &blk)) {
        if (s->q_on) {
            sp_event_t q = {.type = 'Q', .n = blk.n, .blk = &blk};
            emit(s, &q);
        }
        // the detector's thresholds can stay far too high after an artefact (seen after clipping: no beat for
        // over a minute in good signal). No detection for relearn_s (SP_RELEARN_S) while the block has activity
        // (filtered peak-to-peak > 0.25 mV), no sample at a rail and is not flat: learn the levels again. Fixed
        // limits, independent of the tuned quality thresholds (so the beats are the same for every setting).
        uint32_t last_r = s->rh_n ? s->rhist[(s->rh_n - 1) % SP_RHIST] : 0;
        if (s->relearn_s && s->rh_n && s->n - last_r > s->relearn_s * ES_FS && s->n - s->relearn_n > s->relearn_s * ES_FS &&
            blk.ypp > 0.25f && blk.rail_n == 0 && !(blk.raw & (SQ_LEADOFF | SQ_FLAT))) {
            pt_relearn(&s->pt);
            s->relearn_n = s->n;
            s->relearns++;
        }
        if (s->sq_on && blk.changed) {  // bad signal started / ended: value = reason bits (sqi.h SQ_*)
            sp_event_t w = {.type = 'W', .n = blk.n, .a = blk.bad ? RH_EV_SQ_START : RH_EV_SQ_END, .g = blk.reason};
            emit(s, &w);
            status_line(s, blk.n);
        } else if (blk.n > s->h_last && blk.n - s->h_last >= 15u * ES_FS) {
            status_line(s, blk.n);  // no beats for a while (flat line, lead-off): the status line still comes
        }
    }
    uint32_t base = s->n - s->pt.n;  // detector and beat cutter count from their last reset
    bs_push(&s->bs, y);
    pt_beat_t det;
    // the detector's search-back can report a peak it already reported (seen right after joining a stream):
    // keep one detection per 200 ms, or the same beat is cut and classified twice
    uint32_t last_r = s->rh_n ? s->rhist[(s->rh_n - 1) % SP_RHIST] : 0;
    if (pt_process(&s->pt, y, &det) && !(s->rh_n && det.r + base <= last_r + 72)) {
        s->st.dets++;
        sq_detection(&s->sq, det.amp);
        sp_event_t e = {.type = 'R', .n = det.r + base, .a = det.searchback, .f = det.amp};
        emit(s, &e);
        bs_add_r(&s->bs, det.r);
        s->rhist[s->rh_n++ % SP_RHIST] = det.r + base;
    }
    bs_beat_t b;
    while (bs_pop(&s->bs, &b)) {
        s->st.beats++;
        b.r += base;
        b.pkt.hdr.beat = b.r;
        b.pkt.hdr.record = s->record;
        float corr = sq_beat(&s->sq, b.pkt.s, b.n_valid);
        if (s->q_on) {
            sp_event_t t = {.type = 'T', .n = b.r, .f = corr};
            emit(s, &t);
        }
        if (s->held_n == SP_HOLD) {  // nothing detected for a long time: give up waiting on the oldest
            classify(s, &s->held[0], 0);
            memmove(&s->held[0], &s->held[1], (SP_HOLD - 1) * sizeof s->held[0]);
            s->held_n--;
        }
        s->held[s->held_n++] = b;
    }
    release(s);
    if (s->raw_on) {
        sp_event_t e = {.type = 'A', .n = s->n, .a = (int32_t)code, .b = (int32_t)(y * 1000.0f)};
        emit(s, &e);
    }
    s->last_code = code;
    s->have_last = true;
    s->n++;
    s->st.samples++;
}

void sp_resync(sp_state_t *s, uint32_t first)
{
    sp_reset_detector(s);
    s->n = first;
    s->have_last = false;
}

void sp_frame(sp_state_t *s, const es_frame_t *f)
{
    if (f->first != s->n) s->n = f->first;  // stream_rx keeps them equal; defensive
    s->zero = f->zero_code;
    s->cpm = f->cpm_x10 ? f->cpm_x10 / 10.0f : 600.0f;
    if ((f->flags & ES_F_RESTART) && s->have_record && f->record != s->record) {
        // the node switched to another record = another patient: forget everything learned about
        // the last one (detector levels, RR history, rhythm, QRS reference, beat shapes)
        sp_reset_detector(s);
        sq_config_t c = s->sq.cfg;
        sq_init(&s->sq, &c);
        s->patients++;
        sp_event_t p = {.type = 'P', .n = f->first, .a = f->record, .b = s->record};
        emit(s, &p);
        sp_event_t w = {.type = 'W', .n = f->first, .a = RH_EV_PATIENT, .g = (float)f->record};
        emit(s, &w);
    }
    s->record = f->record;
    s->have_record = true;
    s->frame_lo = f->flags & ES_F_LEADOFF;
    if (f->flags & ES_F_RESTART) {
        sp_event_t e = {.type = 'S', .n = f->first, .a = f->record};
        emit(s, &e);
    }
    for (int k = 0; k < f->n_marks; k++) {
        sp_event_t e = {.type = 'M', .n = f->first + f->marks[k].off, .a = f->marks[k].label % 5};
        emit(s, &e);
    }
    for (int k = 0; k < f->n; k++) sample(s, f->s[k]);
}

void sp_gap(sp_state_t *s, uint32_t first_missing, uint32_t n_missing, int action, uint16_t next_code)
{
    sp_event_t e = {.type = 'G', .n = first_missing, .a = (int32_t)n_missing, .b = action};
    emit(s, &e);
    s->n = first_missing;
    if (action == SR_GAP_INTERP && s->have_last) {
        // straight line from the last real sample to the first one after the gap
        for (uint32_t k = 1; k <= n_missing; k++) {
            sample(s, s->last_code + (next_code - s->last_code) * (float)k / (float)(n_missing + 1));
            s->st.interp++;
        }
    } else {
        sp_reset_detector(s);
        s->n = first_missing + n_missing;
        s->have_last = false;
    }
}

int sp_format(char *buf, size_t len, const sp_event_t *e)
{
    switch (e->type) {
    case 'S': return snprintf(buf, len, "S,%" PRIu32 ",%" PRId32, e->n, e->a);
    case 'K': return snprintf(buf, len, "K,%" PRIu32 ",%c,%c,%.2f,%s", e->n, e->pred >= 0 ? LBL[e->pred % 5] : '-',
                              e->a >= 0 ? LBL[e->a % 5] : '-', (double)e->f, e->b < 0 ? "-" : e->b ? "agree" : "DIFFER");
    case 'P': return snprintf(buf, len, "EVT,patient,record=%" PRId32 ",previous=%" PRId32 ",n=%" PRIu32
                              ": new patient, the hub starts afresh", e->a, e->b, e->n);
    case 'M': return snprintf(buf, len, "M,%" PRIu32 ",%c", e->n, LBL[e->a % 5]);
    case 'R': return snprintf(buf, len, "R,%" PRIu32 ",%.3f,%" PRId32, e->n, e->f, e->a);
    case 'C':
        return snprintf(buf, len, "C,%" PRIu32 ",%c,%.2f,%" PRId32 ",%c", e->n, e->pred >= 0 ? LBL[e->pred] : '-',
                        e->f, e->a, e->b == 2 ? '~' : e->b ? '?' : '-');
    case 'G':
        return snprintf(buf, len, "G,%" PRIu32 ",%" PRId32 ",%s", e->n, e->a, e->b == SR_GAP_INTERP ? "interp" : "reset");
    case 'X': return e->beat && e->rr ? sp_format_x(buf, len, e->n, e->beat, e->rr) : snprintf(buf, len, "X,%" PRIu32, e->n);
    case 'H': {
        char st[8], q[8];
        rh_state_str((uint8_t)e->b, st);
        sq_reason_str(e->q, q);
        return snprintf(buf, len, "H,%" PRIu32 ",%.1f,%s,%.3f,%.2f,%" PRId32 ",%" PRId32 ",%s", e->n, e->a / 10.0, st,
                        (double)e->f, (double)e->g, e->c, e->d, q);
    }
    case 'W':
        if (e->a == RH_EV_SQ_START || e->a == RH_EV_SQ_END) {
            char q[8];
            sq_reason_str((uint8_t)e->g, q);
            return snprintf(buf, len, "W,%" PRIu32 ",%s,%s", e->n, rh_event_name(e->a), q);
        }
        return snprintf(buf, len, "W,%" PRIu32 ",%s,%.2f", e->n, rh_event_name(e->a), (double)e->g);
    case 'Q': return e->blk ? sp_format_q(buf, len, e->blk) : snprintf(buf, len, "Q,%" PRIu32, e->n);
    case 'T': return snprintf(buf, len, "T,%" PRIu32 ",%.4f", e->n, (double)e->f);
    case 'A': return snprintf(buf, len, "A,%" PRIu32 ",%" PRId32 ",%" PRId32, e->n, e->a, e->b);
    default: return snprintf(buf, len, "?,%c", e->type);
    }
}

int sp_format_x(char *buf, size_t len, uint32_t n, const bs_beat_t *b, const float *rr)
{
    int k = snprintf(buf, len, "X,%" PRIu32 ",%u,%.4f,%.4f,%.4f,%.4f,", n, b->n_valid, (double)rr[0], (double)rr[1],
                     (double)rr[2], (double)rr[3]);
    for (int i = 0; i < ECG_N_SAMPLES && k + 3 < (int)len; i++) k += snprintf(buf + k, len - k, "%02x", (uint8_t)b->pkt.s[i]);
    return k;
}

int sp_format_q(char *buf, size_t len, const sq_block_t *b)
{
    char raw[8], rs[8];
    sq_reason_str(b->raw, raw);
    sq_reason_str(b->reason, rs);
    return snprintf(buf, len, "Q,%" PRIu32 ",%s,%d,%s,%.4f,%.4f,%.5f,%.4f,%.5f,%.4f,%d,%.4f,%.4f,%.4f,%.4f", b->n, raw,
                    b->bad, rs, (double)b->pp_raw, (double)b->ypp, (double)b->hf, (double)b->qrs, (double)b->hf_r,
                    (double)b->pp_r, b->rail_n, (double)b->corr[0], (double)b->corr[1], (double)b->corr[2],
                    (double)b->corr[3]);
}

void sp_status(const sp_state_t *s, bp_status_t *o)
{
    o->hr_bpm = s->rh.hr_bpm;
    o->rhythm = s->rh.state;
    o->sq = s->sq_on && s->sq.bad ? s->sq.reason : 0;
    if (o->sq) o->flags |= BP_F_SQ_BAD;
    if (s->sq_on) o->flags |= BP_F_GATE;
    o->v_60 = s->rh.v_60;
    o->s_60 = s->rh.s_60;
    o->nrmssd = s->rh.nrmssd;
    o->pdiff = s->rh.pdiff;
    o->last_cls = s->last_cls;
    o->last_flag = s->last_flag;
    o->n = s->n;
    o->beats = s->st.classified;
}

void sp_models(const sp_state_t *s, bp_models_t *m)
{
    m->flags = (s->rf_on && rf_available() ? BP_M_SHADOW_ON : 0) | (rf_available() ? BP_M_RF : 0) |
               (s->rh.cfg.af_ml ? BP_M_AF_ML_ON : 0) | (rh_ml_available() ? BP_M_AF_ML : 0) |
               (classifier_get() ? BP_M_CNN : 0) | (s->rh.rule_irr ? BP_M_RULE_IRR : 0) |
               (s->rh.ml_valid ? BP_M_ML_VALID : 0);
    m->rf_trees = (uint8_t)(rf_trees() > 255 ? 255 : rf_trees());
    m->af_p = s->rh.ml_valid ? 1.0f / (1.0f + expf(-s->rh.ml_z)) : 0.0f;
    m->agree = s->rf_n ? (float)s->rf_agree / s->rf_n : 0.0f;
    m->alarms_confirmed = s->rf_alarm ? (float)s->rf_alarm_agree / s->rf_alarm : 0.0f;
    m->cnn_alarms = s->rf_alarm;
    m->rf_beats = s->rf_n;
    m->n = s->n;
}

int sp_format_beat_hex(char *buf, size_t len, const bs_beat_t *b)
{
    int k = snprintf(buf, len, "B,%" PRIu32 ",%" PRIu32 ",%u,%u,", b->pkt.hdr.seq, b->r, b->n_valid, b->pkt.hdr.rr_ms);
    for (int i = 0; i < ECG_N_SAMPLES && k + 3 < (int)len; i++) k += snprintf(buf + k, len - k, "%02X", (uint8_t)b->pkt.s[i]);
    return k;
}

int sp_format_stat(char *buf, size_t len, double t_s, const sr_stats_t *r, const sp_state_t *p, uint32_t qdrop)
{
    // t, frames rx, dup, late, retx, nacks, gaps interp, gaps reset, samples lost, samples, detections, beats,
    // classified, queue drops
    return snprintf(buf, len,
                    "STAT,%.1f,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32,
                    t_s, r->rx, r->dup, r->late, r->retx, r->nacks, r->gaps_interp, r->gaps_reset, r->samples_lost,
                    p->st.samples, p->st.dets, p->st.beats, p->st.classified, qdrop);
}
