// Closed-loop PC test of Mode D: the node's frame builder, a lossy radio model, and the hub's real
// receiver (stream_rx) and processing (stream_proc) code. NACKs from the receiver really trigger
// resends from the simulated node, which can be lost again. Prints the same lines as the S3 hub,
// so tools/mode_d_check.py scores it like a hardware log.
//
//   host_stream --image ecg_library.bin [--index 0 | --record 233]   one record of a library
//   host_stream --image ecg_library.bin --playlist 0,3,1 --switch-s 120   records in turn, as with key n
//   host_stream --image ecg_record.bin [--loss 0.05] [--burst-every 60 --burst-ms 1000] [--dup 0.01]
//               [--reorder 0.01] [--nack 1] [--depth 3] [--interp 90] [--seed 1] [--minutes 0]
//               [--demo-classifier]   (a width rule, not a model: only tests the classifier path)
//               [--af-nrmssd 0.15] [--af-pdiff 0.60] [--af-enter 20] [--af-exit 32]   rhythm monitor
//               [--af-ml 1] [--af-ml-z 0.0]   learned irregular-rhythm model instead of the rule (put before --af-enter)
//               [--shadow 1]          shadow model: K lines (the random forest's class for every beat)
//               [--preds file]        replay classes from a file (one of NSVFQ per line, in beat order;
//                                     lowercase = below the confidence floor), e.g.
//                                     the INT8 model's outputs from training/12_rhythm_check.py
//               [--conf-floor 0.7]    S/V/F calls below it get the '?' flag
//               [--v-per-min 12] [--s-per-min 20] [--vrun-all 1]   pattern alarms
//               [--q] [--sq 1]        Q / T signal-quality lines; --sq 0 turns the signal-quality gate off
//               [--sq-hf 0.2] [--sq-pp 99] [--sq-corr 0.7] [--sq-beats 2] [--sq-flat 0.04] [--sq-hold 2]
//               [--sq-clip 10]        rail samples in a block that mean clipping
//               [--relearn-s 8]       detector re-learns after this long without an R-peak (0 = never)
//               [--fault leadoff:120:10]   a node test fault (flat|leadoff|noise|clip) at 120 s for 10 s
//                                     (repeatable; the same faults as keys f e z c on the C5)
//               [--ble]               BLE lines: the feature 5 packets as hex (BLE,S status once a second of stream,
//                                     BLE,A per alert, BLE,B per beat, BLE,M models once a second), for stream_fw/tools/ble_proto.py --check
//               [--x]                 X lines: the exact classifier inputs (beat + 4 RR features), for
//                                     training/10_s3_check.py, which runs the INT8 model on them
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "analog_image.h"
#include "rf_shadow.h"
#include "classifier.h"
#include "stream_proc.h"
#include "stream_rx.h"
#include "stream_tx.h"

// ---------------------------------------------------------------- options + rng
static double o_loss, o_dup, o_reorder, o_burst_every, o_burst_ms = 1000, o_minutes;
static int o_nack = 1, o_depth = 3, o_interp = ES_N, o_demo, o_x;
static rh_config_t o_rh;
static sq_config_t o_sq;
static int o_shadow;
static int o_q, o_sq_on = 1, n_faults, o_relearn = -1, o_ble;
static uint32_t ble_alerts, ble_last_s = UINT32_MAX;
static struct { int type; double start_s, len_s; } faults[16];
static float o_floor = -1;  // -1 = firmware default
static unsigned long long rng_s = 1;
static double rnd(void)
{
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return (rng_s >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------- demo classifier (--demo-classifier)
// NOT a model: a width rule that only exercises the classifier hook, C lines and the scorer's confusion
// matrix on the PC. Wide QRS (many high samples just after R) -> V, else N.
static int demo_init(void) { return 0; }
static int demo_run(const int8_t *x, const float *rr, float *conf)
{
    int wide = 0;
    for (int i = 0; i < 25; i++) wide += x[i] > 0;  // above half scale
    (void)rr;
    *conf = 1.0f;
    return wide > 4 ? 2 : 0;
}
static const classifier_t demo = {"demo-width-rule", demo_init, demo_run, NULL, NULL};

// ---------------------------------------------------------------- replay classifier (--preds)
static char *rp_buf;
static size_t rp_n, rp_i;
static int replay_init(void) { return rp_buf ? 0 : -1; }
static int replay_run(const int8_t *x, const float *rr, float *conf)
{
    (void)x, (void)rr;
    if (rp_i >= rp_n) return -1;
    char ch = rp_buf[rp_i++];
    *conf = ch >= 'a' ? 0.3f : 1.0f;  // lowercase = a call below the confidence floor
    const char *L = "NSVFQ", *c = strchr(L, ch >= 'a' ? ch - 32 : ch);
    return c ? (int)(c - L) : -1;
}
static const classifier_t replay = {"replay", replay_init, replay_run, NULL, NULL};

// ---------------------------------------------------------------- event queue (binary heap on time)
typedef struct { double t; int kind; es_frame_t f; es_nack_t nk; } ev_t;  // kind 0 frame->hub, 1 nack->node
static ev_t *heap;
static int heap_n, heap_cap;
static void ev_push(const ev_t *e)
{
    if (heap_n == heap_cap) {
        heap_cap = heap_cap ? 2 * heap_cap : 1024;
        heap = realloc(heap, heap_cap * sizeof *heap);
    }
    int i = heap_n++;
    heap[i] = *e;
    while (i && heap[(i - 1) / 2].t > heap[i].t) {
        ev_t t = heap[i];
        heap[i] = heap[(i - 1) / 2];
        heap[(i - 1) / 2] = t;
        i = (i - 1) / 2;
    }
}
static int ev_pop(ev_t *out)
{
    if (!heap_n) return 0;
    *out = heap[0];
    heap[0] = heap[--heap_n];
    for (int i = 0;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < heap_n && heap[l].t < heap[m].t) m = l;
        if (r < heap_n && heap[r].t < heap[m].t) m = r;
        if (m == i) break;
        ev_t t = heap[i];
        heap[i] = heap[m];
        heap[m] = t;
        i = m;
    }
    return 1;
}

// ---------------------------------------------------------------- radio model
static unsigned long long n_air, n_lost;
static int in_burst(double t)
{
    if (o_burst_every <= 0) return 0;
    double p = fmod(t, o_burst_every * 1000.0);
    return p >= o_burst_every * 1000.0 - o_burst_ms;  // outage at the end of each period
}
static void air_frame(const es_frame_t *f, double t)
{
    n_air++;
    if (in_burst(t) || rnd() < o_loss) {
        n_lost++;
        return;
    }
    ev_t e = {.t = t + 2 + 6 * rnd(), .kind = 0, .f = *f};
    if (rnd() < o_reorder) e.t += 300;  // overtaken by the next frame
    ev_push(&e);
    if (rnd() < o_dup) {
        e.t += 1;
        ev_push(&e);
    }
}

// ---------------------------------------------------------------- node (resend ring as on the C5)
#define NODE_RING 32
static es_frame_t node_ring[NODE_RING];
static unsigned long long node_resent, node_resend_miss;

// ---------------------------------------------------------------- hub
static sr_state_t rx;
static sp_state_t proc;
static double now_ms;

static void ble_hex(char kind, const uint8_t *p, int n)
{
    printf("BLE,%c,", kind);
    for (int i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

static void on_event(void *ctx, const sp_event_t *e)
{
    char line[512];
    sp_format(line, sizeof line, e);
    puts(line);
    if (!o_ble) return;
    uint8_t pk[BP_STATUS_LEN];
    if (e->type == 'C') {
        bp_pack_beat_rf(pk, e->pred, e->b, e->f, e->n, e->a, proc.rf_last);
        ble_hex('B', pk, BP_BEAT_LEN);
    } else if (e->type == 'W') {
        bool sqe = e->a == RH_EV_SQ_START || e->a == RH_EV_SQ_END;
        bp_pack_alert(pk, e->a, e->g, sqe ? (uint8_t)e->g : (proc.sq.bad ? proc.sq.reason : 0), proc.rh.state, e->n);
        ble_alerts++;
        ble_hex('A', pk, BP_ALERT_LEN);
    }
}
static void on_frame(void *ctx, const es_frame_t *f)
{
    sp_frame(&proc, f);
    if (o_ble && proc.n / ES_FS != ble_last_s) {  // the hub sends its status once a second
        ble_last_s = proc.n / ES_FS;
        bp_status_t st = {.flags = BP_F_LIVE | (classifier_get() ? BP_F_MODEL : 0), .alerts = ble_alerts};
        sp_status(&proc, &st);
        uint8_t pk[BP_STATUS_LEN];
        bp_pack_status(pk, &st);
        ble_hex('S', pk, BP_STATUS_LEN);
        bp_models_t md = {0};
        sp_models(&proc, &md);
        uint8_t mk[BP_MODELS_LEN];
        bp_pack_models(mk, &md);
        ble_hex('M', mk, BP_MODELS_LEN);
    }
}
static void on_gap(void *ctx, uint32_t first, uint32_t n, int action, uint16_t next)
{
    sp_gap(&proc, first, n, action, next);
}
static void on_resync(void *ctx, uint32_t seq, uint32_t first)
{
    printf("EVT,resync,seq=%u,first=%u\n", seq, first);
    sp_resync(&proc, first);
}
static void on_nack(void *ctx, uint32_t seq, uint8_t count)
{
    printf("N,%u,%u\n", seq, count);
    n_air++;
    if (in_burst(now_ms) || rnd() < o_loss) {  // the request itself can be lost
        n_lost++;
        return;
    }
    ev_t e = {.t = now_ms + 2 + 4 * rnd(), .kind = 1};
    e.nk = (es_nack_t){.magic = ES_MAGIC, .ver = ES_VERSION, .type = ES_TYPE_NACK, .seq = seq, .count = count};
    ev_push(&e);
}

static void stat_line(void)
{
    char line[256];
    sp_format_stat(line, sizeof line, now_ms / 1000.0, &rx.st, &proc, 0);
    puts(line);
}

int main(int argc, char **argv)
{
    rh_default_config(&o_rh);
    sq_default_config(&o_sq);
    const char *image = NULL;
    int o_index = 0, o_record = 0, n_pl = 0, pl[AI_LIB_MAX];
    double o_switch_s = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "0";
        if (!strcmp(a, "--image")) image = v;
        else if (!strcmp(a, "--index")) o_index = atoi(v);      // library: record by position
        else if (!strcmp(a, "--record")) o_record = atoi(v);    // library: record by MIT-BIH number
        else if (!strcmp(a, "--switch-s")) o_switch_s = atof(v);  // with --playlist: seconds per record
        else if (!strcmp(a, "--playlist")) {                    // library indices, e.g. 0,3,1
            for (const char *q = v; *q && n_pl < AI_LIB_MAX;) {
                pl[n_pl++] = atoi(q);
                while (*q && *q != ',') q++;
                if (*q == ',') q++;
            }
        }
        else if (!strcmp(a, "--loss")) o_loss = atof(v);
        else if (!strcmp(a, "--dup")) o_dup = atof(v);
        else if (!strcmp(a, "--reorder")) o_reorder = atof(v);
        else if (!strcmp(a, "--burst-every")) o_burst_every = atof(v);
        else if (!strcmp(a, "--burst-ms")) o_burst_ms = atof(v);
        else if (!strcmp(a, "--nack")) o_nack = atoi(v);
        else if (!strcmp(a, "--depth")) o_depth = atoi(v);
        else if (!strcmp(a, "--interp")) o_interp = atoi(v);
        else if (!strcmp(a, "--seed")) rng_s = strtoull(v, 0, 10) * 2654435761ULL + 1;
        else if (!strcmp(a, "--minutes")) o_minutes = atof(v);
        else if (!strcmp(a, "--demo-classifier")) { o_demo = 1; continue; }
        else if (!strcmp(a, "--x")) { o_x = 1; continue; }
        else if (!strcmp(a, "--preds")) {
            FILE *pf = fopen(v, "r");
            if (!pf) { perror(v); return 1; }
            rp_buf = malloc(1 << 20);
            int ch;
            while ((ch = fgetc(pf)) != EOF && rp_n < (1u << 20))
                if (strchr("NSVFQnsvfq", ch)) rp_buf[rp_n++] = (char)ch;
            fclose(pf);
        }
        else if (!strcmp(a, "--conf-floor")) o_floor = (float)atof(v);
        else if (!strcmp(a, "--af-ml")) {
            if (!rh_set_ml(&o_rh, atoi(v) != 0) && atoi(v)) { fprintf(stderr, "--af-ml: no learned model built in\n"); return 2; }
        }
        else if (!strcmp(a, "--af-ml-z")) o_rh.af_ml_z = (float)atof(v);
        else if (!strcmp(a, "--shadow")) o_shadow = atoi(v);
        else if (!strcmp(a, "--af-nrmssd")) o_rh.af_nrmssd = (float)atof(v);
        else if (!strcmp(a, "--af-pdiff")) o_rh.af_pdiff = (float)atof(v);
        else if (!strcmp(a, "--af-enter")) o_rh.af_enter = atoi(v);
        else if (!strcmp(a, "--af-exit")) o_rh.af_exit = atoi(v);
        else if (!strcmp(a, "--v-per-min")) o_rh.v_per_min = atoi(v);
        else if (!strcmp(a, "--s-per-min")) o_rh.s_per_min = atoi(v);
        else if (!strcmp(a, "--vrun-all")) o_rh.vrun_all = atoi(v) != 0;
        else if (!strcmp(a, "--q")) { o_q = 1; continue; }
        else if (!strcmp(a, "--ble")) { o_ble = 1; continue; }
        else if (!strcmp(a, "--sq")) o_sq_on = atoi(v);
        else if (!strcmp(a, "--sq-hf")) o_sq.hf_ratio = (float)atof(v);
        else if (!strcmp(a, "--sq-pp")) o_sq.pp_ratio = (float)atof(v);
        else if (!strcmp(a, "--sq-corr")) o_sq.corr_min = (float)atof(v);
        else if (!strcmp(a, "--sq-beats")) o_sq.bad_beats = atoi(v);
        else if (!strcmp(a, "--sq-flat")) o_sq.flat_mv = (float)atof(v);
        else if (!strcmp(a, "--sq-hold")) o_sq.hold = atoi(v);
        else if (!strcmp(a, "--sq-clip")) o_sq.clip_n = atoi(v);
        else if (!strcmp(a, "--relearn-s")) o_relearn = atoi(v);
        else if (!strcmp(a, "--fault")) {
            char name[16];
            double t0, len;
            if (n_faults >= 16 || sscanf(v, "%15[a-z]:%lf:%lf", name, &t0, &len) != 3) {
                fprintf(stderr, "--fault type:start_s:len_s\n");
                return 2;
            }
            int type = 0;
            for (int k = 1; k <= ST_FAULT_CLIP; k++)
                if (!strcmp(name, st_fault_name(k))) type = k;
            if (!type) { fprintf(stderr, "fault types: flat leadoff noise clip\n"); return 2; }
            faults[n_faults].type = type;
            faults[n_faults].start_s = t0;
            faults[n_faults++].len_s = len;
        }
        else { fprintf(stderr, "unknown option %s\n", a); return 2; }
        i++;
    }
    if (!image) { fprintf(stderr, "usage: host_stream --image ecg_record.bin [options]\n"); return 2; }
    FILE *fp = fopen(image, "rb");
    if (!fp) { perror(image); return 1; }
    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void *buf = malloc(size);
    if (fread(buf, 1, size, fp) != (size_t)size) { perror("read"); return 1; }
    fclose(fp);
    static ai_image_t imgs[AI_LIB_MAX];
    char err[96];
    int n_rec = ai_lib_count(buf, size);
    if (n_rec == 0) { fprintf(stderr, "bad image: neither a record nor a library\n"); return 1; }
    if (o_record > 0) {
        o_index = -1;
        for (int k = 0; k < n_rec; k++)
            if (ai_lib_record(buf, size, k) == o_record) o_index = k;
        if (o_index < 0) { fprintf(stderr, "record %d is not in %s\n", o_record, image); return 1; }
    }
    if (n_pl == 0) pl[n_pl++] = o_index;
    else if (o_switch_s <= 0) { fprintf(stderr, "--playlist needs --switch-s seconds\n"); return 2; }
    for (int k = 0; k < n_pl; k++)
        if (ai_lib_open(buf, size, pl[k], &imgs[k], true, err, sizeof err)) {
            fprintf(stderr, "bad image (index %d): %s\n", pl[k], err);
            return 1;
        }
    ai_image_t img = imgs[0];

    sr_config_t cfg;
    sr_default_config(&cfg);
    cfg.nack_on = o_nack;
    cfg.depth = o_depth;
    cfg.interp_max = o_interp;
    sr_callbacks_t cb = {.on_frame = on_frame, .on_gap = on_gap, .on_nack = on_nack, .on_resync = on_resync};
    sr_init(&rx, &cfg, &cb);
    sp_init(&proc, on_event, NULL);
    proc.x_on = o_x;
    rh_init(&proc.rh, &o_rh);
    sq_init(&proc.sq, &o_sq);
    proc.q_on = o_q;
    proc.sq_on = o_sq_on;
    proc.rf_on = o_shadow != 0;
    if (o_relearn >= 0) proc.relearn_s = (uint32_t)o_relearn;
    if (o_floor >= 0) proc.conf_floor = o_floor;
    if (o_demo) classifier_register(&demo);
    if (rp_buf) classifier_register(&replay);
    classifier_start();  // none registered by default: C lines show '-'
    printf("EVT,host_stream,record=%u,loss=%.3f,burst_every=%.0f,burst_ms=%.0f,dup=%.3f,reorder=%.3f,nack=%d,depth=%d,interp=%d\n",
           img.hdr->record, o_loss, o_burst_every, o_burst_ms, o_dup, o_reorder, o_nack, o_depth, o_interp);

    st_state_t tx;
    st_init(&tx, &imgs[0]);
    uint32_t total = img.hdr->n_samples;
    if (o_minutes > 0 && o_minutes * 60 * ES_FS < total) total = (uint32_t)(o_minutes * 60 * ES_FS);
    uint32_t switch_n = (uint32_t)(o_switch_s * ES_FS), next_switch = switch_n;
    int pl_i = 0;
    if (n_pl > 1) total = switch_n * (uint32_t)n_pl;  // each record for --switch-s seconds
    es_frame_t f = {0};
    double t_stat = 10000;
    uint16_t code;
    int label;
    for (;;) {
        // node: produce the next frame (sample clock = stream index / 360 Hz)
        if (tx.first < total && (tx.loops == 0 || n_pl > 1)) {
            if (n_pl > 1 && tx.first >= next_switch) {  // node key n: next record, at a frame boundary
                pl_i++;
                next_switch += switch_n;
                st_set_image(&tx, &imgs[pl_i]);
                printf("EVT,record,index=%d,record=%u,first=%u\n", pl[pl_i], imgs[pl_i].hdr->record, tx.first);
            }
            for (int k = 0; k < n_faults; k++)  // test faults start at a frame boundary, as on the C5
                if (faults[k].type && tx.first >= faults[k].start_s * ES_FS) {
                    st_fault(&tx, faults[k].type, (float)faults[k].len_s);
                    printf("EVT,fault,%s,%.0fs,first=%u\n", st_fault_name(faults[k].type), faults[k].len_s, tx.first);
                    faults[k].type = 0;
                }
            while (!st_add_sample(&tx, &f, &code, &label)) {}
            double t_ready = (f.first + f.n) * 1000.0 / ES_FS;
            node_ring[f.seq % NODE_RING] = f;
            // hub: everything that happens before this frame is on air, in 10 ms ticks
            while (now_ms + 10 <= t_ready) {
                now_ms += 10;
                ev_t e;
                while (heap_n && heap[0].t <= now_ms && ev_pop(&e)) {
                    if (e.kind == 0) {
                        sr_push(&rx, &e.f, (uint32_t)e.t);
                    } else {  // node answers a NACK from its ring
                        for (uint32_t s = e.nk.seq; s != e.nk.seq + e.nk.count; s++) {
                            const es_frame_t *g = &node_ring[s % NODE_RING];
                            if (g->seq != s || g->magic != ES_MAGIC) { node_resend_miss++; continue; }
                            es_frame_t r = *g;
                            r.flags |= ES_F_RETX;
                            node_resent++;
                            air_frame(&r, e.t + 1);
                        }
                    }
                }
                sr_tick(&rx, (uint32_t)now_ms);
                if (now_ms >= t_stat) { stat_line(); t_stat += 10000; }
            }
            air_frame(&f, t_ready);
            f.n = 0;
            continue;
        }
        // all frames sent: let the last ones arrive, then give up on whatever is still missing
        double t_end = now_ms + 3000;
        while (now_ms < t_end) {
            now_ms += 10;
            ev_t e;
            while (heap_n && heap[0].t <= now_ms && ev_pop(&e)) {
                if (e.kind == 0) sr_push(&rx, &e.f, (uint32_t)e.t);
            }
            sr_tick(&rx, (uint32_t)now_ms);
        }
        sr_flush(&rx);
        sp_flush(&proc);  // the last beats have no next R-peak
        break;
    }
    stat_line();
    if (proc.rf_on)
        printf("EVT,shadow,trees=%d,beats=%u,agree=%u,cnn_alarms=%u,alarms_confirmed=%u\n", rf_trees(), proc.rf_n,
               proc.rf_agree, proc.rf_alarm, proc.rf_alarm_agree);
    if (o_rh.af_ml) printf("EVT,af_ml,z=%.4f,enter=%d,exit=%d\n", o_rh.af_ml_z, o_rh.af_enter, o_rh.af_exit);
    printf("EVT,rhythm,beats=%u,s_in_af=%u,af_nrmssd=%.3f,af_pdiff=%.2f,af_enter=%d,af_exit=%d\n", proc.rh.beats,
           proc.rh.s_in_af, o_rh.af_nrmssd, o_rh.af_pdiff, o_rh.af_enter, o_rh.af_exit);
    printf("EVT,sq,on=%d,blocks=%u,bad_blocks=%u,noisy_beats=%u,pauses_not_reported=%u,hf=%.3f,pp=%.2f,corr=%.2f,"
           "beats=%d,flat=%.3f,hold=%d,clip=%d,relearns=%u\n", proc.sq_on, proc.sq.blocks, proc.sq.bad_blocks, proc.noisy,
           proc.rh.sq_pauses,
           o_sq.hf_ratio, o_sq.pp_ratio, o_sq.corr_min, o_sq.bad_beats, o_sq.flat_mv, o_sq.hold, o_sq.clip_n, proc.relearns);
    printf("EVT,host_done,frames=%u,air=%llu,lost_on_air=%llu,resent=%llu,resend_miss=%llu\n", tx.seq, n_air, n_lost,
           node_resent, node_resend_miss);
    return 0;
}
