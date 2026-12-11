#include "rhythm.h"
#include <math.h>
#include <string.h>

#include "rhythm_ml_model.h"

#define FS 360u

void rh_default_config(rh_config_t *c)
{
    c->af_nrmssd = 0.15f;
    c->af_pdiff = 0.60f;
    c->af_enter = 20;
    c->af_exit = 32;
    c->af_ml = AFML_N > 0 && AFML_DEFAULT_ON;
#if AFML_N > 0
    c->af_ml_z = AFML_Z;
    if (c->af_ml) {
        c->af_enter = AFML_ENTER;
        c->af_exit = AFML_EXIT;
    }
#else
    c->af_ml_z = 0;
#endif
    c->brady_bpm = 50.0f;
    c->tachy_bpm = 120.0f;
    c->rate_beats = 8;
    c->pause_s = 2.0f;
    c->vrun = 3;
    c->vrun_all = false;
    c->v_per_min = 12;
    c->s_per_min = 20;
}

void rh_reset(rh_state_t *r)
{
    r->rr_n = 0;
    r->last_valid = false;
    r->prev_cls = -2;  // no previous beat
    r->hr_n = 0;
    r->v_streak = 0;
    r->vt_n = r->st_n = 0;
    r->cls_n = 0;
    r->ml_valid = false;
    r->rule_irr = false;
}

bool rh_ml_available(void) { return AFML_N > 0; }

bool rh_set_ml(rh_config_t *c, bool on)
{
    rh_config_t d;
    rh_default_config(&d);
    c->af_ml = on && AFML_N > 0;
#if AFML_N > 0
    c->af_enter = c->af_ml ? AFML_ENTER : 20;
    c->af_exit = c->af_ml ? AFML_EXIT : 32;
#else
    c->af_enter = d.af_enter;
    c->af_exit = d.af_exit;
#endif
    return c->af_ml;
}

void rh_init(rh_state_t *r, const rh_config_t *c)
{
    memset(r, 0, sizeof *r);
    if (c) r->cfg = *c;
    else rh_default_config(&r->cfg);
    rh_reset(r);
}

const char *rh_event_name(int ev)
{
    static const char *N[] = {"none",       "AF_START",    "AF_END",      "BRADY_START", "BRADY_END",
                              "TACHY_START", "TACHY_END", "PAUSE",       "VRUN",        "VFREQ_START",
                              "VFREQ_END",  "SFREQ_START", "SFREQ_END", "SQ_START",   "SQ_END",
                              "PATIENT"};
    return ev >= 0 && ev <= RH_EV_PATIENT ? N[ev] : "?";
}

void rh_state_str(uint8_t state, char out[8])
{
    int k = 0;
    if (state & RH_AF) out[k++] = 'A';
    if (state & RH_BRADY) out[k++] = 'B';
    if (state & RH_TACHY) out[k++] = 'T';
    if (state & RH_VFREQ) out[k++] = 'V';
    if (state & RH_SFREQ) out[k++] = 'S';
    if (!k) out[k++] = '-';
    out[k] = 0;
}

// RMSSD / mean and the share of large successive differences over the stored RR intervals
static void irregularity(rh_state_t *r)
{
    int m = r->rr_n < RH_WIN ? r->rr_n : RH_WIN;
    r->nrmssd = r->pdiff = 0;
    if (m < RH_WIN / 2) return;
    float x[RH_WIN], mean = 0;
    for (int i = 0; i < m; i++) {  // oldest first
        x[i] = r->rr[(r->rr_n - m + i) % RH_WIN];
        mean += x[i];
    }
    mean /= m;
    float ss = 0;
    int big = 0;
    for (int i = 1; i < m; i++) {
        float d = x[i] - x[i - 1];
        ss += d * d;
        big += fabsf(d) > 0.10f * mean;
    }
    r->nrmssd = sqrtf(ss / (m - 1)) / mean;
    r->pdiff = (float)big / (m - 1);
}

// Learned model: features of the same RR window (oldest first) and the share of S calls among the last
// RH_WIN beats, then a logistic regression (training/18_rhythm_ml.py mirrors this line by line, in float32).
// Returns the logit; r->ml_f holds the features.
static float ml_logit(rh_state_t *r)
{
    int m = r->rr_n < RH_WIN ? r->rr_n : RH_WIN;
    float x[RH_WIN], mean = 0, mn = 1e9f, mx = 0;
    for (int i = 0; i < m; i++) {
        x[i] = r->rr[(r->rr_n - m + i) % RH_WIN];
        mean += x[i];
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    mean /= m;
    float ss = 0, var = 0;
    int big10 = 0, big25 = 0;
    for (int i = 0; i < m; i++) {
        float e = x[i] - mean;
        var += e * e;
        if (i == 0) continue;
        float d = x[i] - x[i - 1];
        ss += d * d;
        big10 += fabsf(d) > 0.10f * mean;
        big25 += fabsf(d) > 0.25f * mean;
    }
    int k = r->cls_n < RH_WIN ? r->cls_n : RH_WIN, s = 0, seen = 0;
    for (int i = 0; i < k; i++) {
        int c = r->cls_ring[i];
        if (c >= 0) {
            seen++;
            s += c == 1;
        }
    }
    float *f = r->ml_f;
    f[0] = sqrtf(ss / (m - 1)) / mean;
    f[1] = (float)big10 / (m - 1);
    f[2] = (float)big25 / (m - 1);
    f[3] = sqrtf(var / m) / mean;
    f[4] = (mx - mn) / mean;
    f[5] = mean;
    f[6] = seen ? (float)s / seen : 0.0f;
    float z = 0;
#if AFML_N > 0
    z = afml_b;
    for (int i = 0; i < AFML_N; i++) z += afml_w[i] * ((f[i] - afml_mu[i]) / afml_sd[i]);
#endif
    r->ml_z = z;
    return z;
}

// beats of a ring within the last 60 s before n (the ring holds stream indices, newest last)
static int count_60(const uint32_t *ring, uint32_t total, uint32_t n)
{
    int k = 0;
    uint32_t m = total < RH_RING ? total : RH_RING;
    for (uint32_t i = 0; i < m; i++) {
        uint32_t t = ring[(total - 1 - i) % RH_RING];
        if (n - t >= 60u * FS) break;
        k++;
    }
    return k;
}

#define ADD(e, v)                    \
    do {                             \
        if (ne < RH_MAX_EV) {        \
            ev[ne] = (e);            \
            val[ne] = (v);           \
            ne++;                    \
        }                            \
    } while (0)

int rh_beat(rh_state_t *r, uint32_t n, float rr_s, int cls, bool unsure, uint8_t sq, int ev[RH_MAX_EV],
            float val[RH_MAX_EV])
{
    const rh_config_t *c = &r->cfg;
    int ne = 0;
    bool noisy = sq & RH_SQ_BEAT;
    int acls = unsure || noisy ? -1 : cls;  // what counts as an alarm-worthy call
    r->beats++;
    if (noisy) r->sq_beats++;

    // per-minute ectopy counts, by stream time
    uint32_t minute = n / (FS * 60u);
    if (minute != r->minute) {
        r->v_last = minute == r->minute + 1 ? r->v_cur : 0;
        r->s_last = minute == r->minute + 1 ? r->s_cur : 0;
        r->v_cur = r->s_cur = 0;
        r->minute = minute;
    }
    if (acls == 2) r->v_cur++;
    if (acls == 1) {
        r->s_cur++;
        if (r->state & RH_AF) r->s_in_af++;
    }

    // pause and V runs: immediate events
    if (rr_s > c->pause_s) {
        if (sq) r->sq_pauses++;  // the signal was bad: the missing beats may just not have been seen
        else ADD(RH_EV_PAUSE, rr_s);
    }
    r->v_streak = (c->vrun_all && !noisy ? cls : acls) == 2 ? r->v_streak + 1 : 0;
    if (r->v_streak == c->vrun) ADD(RH_EV_VRUN, (float)r->v_streak);

    // heart rate: mean of the last 8 RR (all beats; a long pause is left out)
    if (rr_s > 0.2f && rr_s <= c->pause_s && !sq) {
        r->hr_rr[r->hr_n++ % 8] = rr_s;
        int m = r->hr_n < 8 ? r->hr_n : 8;
        float sum = 0;
        for (int i = 0; i < m; i++) sum += r->hr_rr[i];
        r->hr_bpm = 60.0f * m / sum;
    }

    // irregularity on RR intervals that neither start nor end at a V beat: ventricular ectopy (bigeminy,
    // trigeminy, couplets) is regular in its own way and must not look like AF. (An alternation-corrected
    // version that kept V intervals was tried and flagged bigeminy / trigeminy records 233, 208, 119.)
    // a beat in bad signal is left out like a V beat: neither of its RR intervals is used
    int rcls = noisy ? 2 : cls;
    r->cls_ring[r->cls_n++ % RH_WIN] = (int8_t)(noisy ? -1 : cls);
    if (r->cls_n >= 2 * RH_WIN) r->cls_n -= RH_WIN;
    bool valid = rr_s > 0.2f && rr_s <= c->pause_s && rcls != 2 && r->prev_cls != 2 && r->prev_cls != -2 &&
                 !(sq & RH_SQ_GAP);
    if (valid) {
        r->rr[r->rr_n++ % RH_WIN] = rr_s;
        irregularity(r);
        bool enough = r->rr_n >= RH_WIN / 2;
        r->rule_irr = enough && r->nrmssd > c->af_nrmssd && r->pdiff > c->af_pdiff;
        r->ml_valid = AFML_N > 0 && enough;
        if (r->ml_valid) ml_logit(r);  // computed in both modes, so the page can show what each would say
        bool irr = c->af_ml && AFML_N > 0 ? r->ml_valid && r->ml_z > c->af_ml_z : r->rule_irr;
        if (irr) {
            r->above++;
            r->below = 0;
        } else {
            r->below++;
            r->above = 0;
        }
        if (!(r->state & RH_AF) && r->above >= c->af_enter) {
            r->state |= RH_AF;
            ADD(RH_EV_AF_START, r->nrmssd);
        } else if ((r->state & RH_AF) && r->below >= c->af_exit) {
            r->state &= ~RH_AF;
            ADD(RH_EV_AF_END, r->nrmssd);
        }
    }
    r->prev_cls = rcls;

    // brady / tachy with their own persistence
    if (r->hr_n >= 8) {
        bool slow = r->hr_bpm < c->brady_bpm, fast = r->hr_bpm > c->tachy_bpm;
        r->slow = slow ? r->slow + 1 : 0;
        r->fast = fast ? r->fast + 1 : 0;
        r->rate_ok = !slow && !fast ? r->rate_ok + 1 : 0;
        if (!(r->state & RH_BRADY) && r->slow >= c->rate_beats) {
            r->state |= RH_BRADY;
            ADD(RH_EV_BRADY_START, r->hr_bpm);
        }
        if (!(r->state & RH_TACHY) && r->fast >= c->rate_beats) {
            r->state |= RH_TACHY;
            ADD(RH_EV_TACHY_START, r->hr_bpm);
        }
        if ((r->state & (RH_BRADY | RH_TACHY)) && r->rate_ok >= c->rate_beats) {
            int e = (r->state & RH_BRADY) ? RH_EV_BRADY_END : RH_EV_TACHY_END;
            r->state &= ~(RH_BRADY | RH_TACHY);
            ADD(e, r->hr_bpm);
        }
    }

    // frequent V / frequent S over the last 60 s (episode: starts at the limit, ends below half of it)
    if (acls == 2) r->vt[r->vt_n++ % RH_RING] = n;
    if (acls == 1 && !(r->state & RH_AF)) r->st[r->st_n++ % RH_RING] = n;
    r->v_60 = count_60(r->vt, r->vt_n, n);
    r->s_60 = count_60(r->st, r->st_n, n);
    if (!(r->state & RH_VFREQ) && r->v_60 >= c->v_per_min) {
        r->state |= RH_VFREQ;
        ADD(RH_EV_VFREQ_START, (float)r->v_60);
    } else if ((r->state & RH_VFREQ) && 2 * r->v_60 < c->v_per_min) {
        r->state &= ~RH_VFREQ;
        ADD(RH_EV_VFREQ_END, (float)r->v_60);
    }
    if (!(r->state & RH_SFREQ) && r->s_60 >= c->s_per_min) {
        r->state |= RH_SFREQ;
        ADD(RH_EV_SFREQ_START, (float)r->s_60);
    } else if ((r->state & RH_SFREQ) && 2 * r->s_60 < c->s_per_min) {
        r->state &= ~RH_SFREQ;
        ADD(RH_EV_SFREQ_END, (float)r->s_60);
    }
    return ne;
}
