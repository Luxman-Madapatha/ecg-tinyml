#include "stream_rx.h"
#include <string.h>

void sr_default_config(sr_config_t *c)
{
    c->depth = 3;
    c->timeout_ms = 1000;
    c->interp_max = ES_N;
    c->nack_on = true;
    c->nack_retry_ms = 150;
    c->nack_max = 3;
    c->min_wait_ms = 250;
}

void sr_init(sr_state_t *s, const sr_config_t *cfg, const sr_callbacks_t *cb)
{
    memset(s, 0, sizeof *s);
    s->cfg = *cfg;
    s->cb = *cb;
}

static void status(sr_state_t *s, const es_frame_t *f, const char *what)
{
    if (s->cb.on_frame_status) s->cb.on_frame_status(s->cb.ctx, f, what);
}

static void start(sr_state_t *s, const es_frame_t *f)
{
    memset(s->have, 0, sizeof s->have);
    memset(s->done_kind, 0, sizeof s->done_kind);
    s->started = true;
    s->next_seq = s->high_seq = f->seq;
    s->next_first = f->first;
    s->st.resyncs++;
    if (s->cb.on_resync) s->cb.on_resync(s->cb.ctx, f->seq, f->first);
}

static void gap(sr_state_t *s, uint32_t n_missing, uint16_t next_code)
{
    if (n_missing == 0) return;
    int action = n_missing <= s->cfg.interp_max ? SR_GAP_INTERP : SR_GAP_RESET;
    s->st.samples_lost += n_missing;
    if (action == SR_GAP_INTERP) s->st.gaps_interp++;
    else s->st.gaps_reset++;
    if (s->cb.on_gap) s->cb.on_gap(s->cb.ctx, s->next_first, n_missing, action, next_code);
    s->next_first += n_missing;
}

static void release(sr_state_t *s, int i)
{
    const es_frame_t *f = &s->slot[i];
    // samples missing without a missing frame number (should not happen; e.g. a node bug)
    if ((int32_t)(f->first - s->next_first) > 0) gap(s, f->first - s->next_first, f->s[0]);
    s->next_first = f->first;
    if (s->cb.on_frame) s->cb.on_frame(s->cb.ctx, f);
    s->next_first = f->first + f->n;
    s->have[i] = false;
    s->done_seq[i] = f->seq;
    s->done_kind[i] = 1;
    s->st.out_frames++;
}

static void drain(sr_state_t *s, uint32_t now_ms, bool force)
{
    while (s->started && (int32_t)(s->high_seq - s->next_seq) >= 0) {
        int i = s->next_seq % SR_RING;
        if (s->have[i] && s->slot[i].seq == s->next_seq) {
            release(s, i);
            s->next_seq++;
            continue;
        }
        uint32_t waited = now_ms - s->miss_t0[i];
        uint32_t min_wait = s->cfg.nack_on ? s->cfg.min_wait_ms : 0;
        bool give_up = force || waited >= s->cfg.timeout_ms ||
                       ((int32_t)(s->high_seq - s->next_seq) >= s->cfg.depth && waited >= min_wait);
        if (!give_up) break;
        // skip to the next frame held (high_seq is always held until released)
        uint32_t k = s->next_seq + 1;
        while ((int32_t)(s->high_seq - k) > 0 && !(s->have[k % SR_RING] && s->slot[k % SR_RING].seq == k)) k++;
        int j = k % SR_RING;
        if (!(s->have[j] && s->slot[j].seq == k)) break;  // nothing held after all (defensive)
        for (uint32_t m = s->next_seq; m != k; m++) {
            s->done_seq[m % SR_RING] = m;
            s->done_kind[m % SR_RING] = 2;
        }
        gap(s, s->slot[j].first - s->next_first, s->slot[j].s[0]);
        s->next_seq = k;
    }
}

static void nack(sr_state_t *s, uint32_t seq, uint32_t count, uint32_t now_ms)
{
    if (!s->cfg.nack_on || !s->cb.on_nack) return;
    while (count) {
        uint8_t c = count > 255 ? 255 : (uint8_t)count;
        s->cb.on_nack(s->cb.ctx, seq, c);
        s->st.nacks++;
        s->st.nack_frames += c;
        for (uint32_t m = seq; m != seq + c; m++) {
            s->nack_t[m % SR_RING] = now_ms;
            s->nack_n[m % SR_RING]++;
        }
        seq += c;
        count -= c;
    }
}

void sr_push(sr_state_t *s, const es_frame_t *f, uint32_t now_ms)
{
    s->st.rx++;
    if (f->flags & ES_F_RETX) s->st.retx++;
    // a fresh seq 0 that is not a resend means the node rebooted
    bool reboot = s->started && f->seq == 0 && !(f->flags & ES_F_RETX) && s->next_seq != 0;
    if (!s->started || reboot || (int32_t)(f->seq - s->next_seq) < -2 * SR_RING) {
        if (s->started) sr_flush(s);
        start(s, f);
    }
    int32_t d = (int32_t)(f->seq - s->next_seq);
    int i = f->seq % SR_RING;
    if (d < 0) {  // already released or given up
        if (s->done_kind[i] == 1 && s->done_seq[i] == f->seq) {
            s->st.dup++;
            status(s, f, "dup");
        } else {
            s->st.late++;
            status(s, f, "late");
        }
        return;
    }
    if (d >= SR_RING) {  // more than 8 s ahead: everything in between is lost
        sr_flush(s);
        gap(s, f->first - s->next_first, f->s[0]);
        s->next_seq = s->high_seq = f->seq;
    }
    if (s->have[i] && s->slot[i].seq == f->seq) {
        s->st.dup++;
        status(s, f, "dup");
        return;
    }
    s->slot[i] = *f;
    s->have[i] = true;
    status(s, f, (f->flags & ES_F_RETX) ? "retx" : "ok");
    if ((int32_t)(f->seq - s->high_seq) > 0) {
        uint32_t first_missing = s->high_seq + 1, n = f->seq - first_missing;
        for (uint32_t m = first_missing; m != f->seq; m++) {
            int j = m % SR_RING;
            s->miss_t0[j] = now_ms;
            s->nack_n[j] = 0;
        }
        s->high_seq = f->seq;
        if (n) nack(s, first_missing, n, now_ms);
    }
    drain(s, now_ms, false);
}

void sr_tick(sr_state_t *s, uint32_t now_ms)
{
    if (!s->started) return;
    // repeat requests for frames still missing, in runs of consecutive seq
    uint32_t run = 0, run_n = 0;
    for (uint32_t m = s->next_seq; (int32_t)(s->high_seq - m) > 0; m++) {
        int j = m % SR_RING;
        bool want = !(s->have[j] && s->slot[j].seq == m) && s->nack_n[j] < s->cfg.nack_max &&
                    now_ms - s->nack_t[j] >= s->cfg.nack_retry_ms;
        if (want) {
            if (!run_n) run = m;
            run_n++;
        } else if (run_n) {
            nack(s, run, run_n, now_ms);
            run_n = 0;
        }
    }
    if (run_n) nack(s, run, run_n, now_ms);
    drain(s, now_ms, false);
}

void sr_flush(sr_state_t *s) { drain(s, 0, true); }
