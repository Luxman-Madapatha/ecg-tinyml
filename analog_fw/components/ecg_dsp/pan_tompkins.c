#include "pan_tompkins.h"
#include <math.h>
#include <string.h>

// scipy.signal.butter(2, [5, 15], btype='band', fs=360, output='sos')
static const float SOS[2][6] = {
    {6.765413257113e-03f, 1.353082651423e-02f, 6.765413257113e-03f, 1.0f, -1.791933833153e+00f, 8.412220576078e-01f},
    {1.0f, -2.0f, 1.0f, 1.0f, -1.919372617080e+00f, 9.287446452057e-01f},
};
#define MWI_N 54          // 150 ms
#define REFRACT 72        // 200 ms
#define TWAVE 130         // 360 ms
#define LEARN (2 * PT_FS) // 2 s learning phase
#define LOCATE 108        // R searched in the 300 ms of input before the MWI peak

void pt_init(pt_state_t *s)
{
    memset(s, 0, sizeof *s);
    s->learn_end = LEARN;
}

void pt_relearn(pt_state_t *s)
{
    s->learn_end = s->n + LEARN;
    s->learn_max = s->learn_sum = 0;
    s->cand_n = 0;
}

float pt_rr_avg(const pt_state_t *s)
{
    if (s->rr_n == 0) return 0;
    int n = s->rr_n < 8 ? s->rr_n : 8;
    float a = 0;
    for (int i = 0; i < n; i++) a += s->rr[i];
    return a / n;
}

static float biquad(const float *c, float *z, float x)
{
    float y = c[0] * x + z[0];
    z[0] = c[1] * x - c[4] * y + z[1];
    z[1] = c[2] * x - c[5] * y;
    return y;
}

static void update_thresholds(pt_state_t *s)
{
    s->thr1 = s->npki + 0.25f * (s->spki - s->npki);
    s->thr2 = 0.5f * s->thr1;
}

// The MWI peak lags the R-peak. The R-peak is the input sample that deviates most from the mean of
// the LOCATE samples before the MWI peak: the R wave for normal beats, the main deflection for wide or
// negative-going ventricular beats. (The band-passed maximum lands late on wide QRS complexes.)
static uint32_t locate_r(const pt_state_t *s, uint32_t mwi_idx, float *amp)
{
    uint32_t span = LOCATE;
    if (span > mwi_idx + 1) span = mwi_idx + 1;
    float mean = 0;
    for (uint32_t k = 0; k < span; k++) mean += s->x_ring[(mwi_idx - k) % PT_RING];
    mean /= span;
    uint32_t best = mwi_idx;
    float bv = -1;
    for (uint32_t k = 0; k < span; k++) {
        uint32_t i = mwi_idx - k;
        float v = fabsf(s->x_ring[i % PT_RING] - mean);
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    *amp = bv;
    return best;
}

static int accept(pt_state_t *s, uint32_t idx, float mwi, float slope, bool sb, pt_beat_t *out)
{
    if (s->last_qrs) {
        float rr = (float)(idx - s->last_qrs);
        s->rr[s->rr_n % 8] = rr;
        s->rr_n++;
    }
    if (sb) s->spki = 0.25f * mwi + 0.75f * s->spki;
    else s->spki = 0.125f * mwi + 0.875f * s->spki;
    update_thresholds(s);
    s->last_qrs = idx;
    s->last_qrs_slope = slope;
    s->cand_n = 0;
    out->r = locate_r(s, idx, &out->amp);
    out->searchback = sb;
    return 1;
}

int pt_process(pt_state_t *s, float x, pt_beat_t *out)
{
    // 1. band-pass 5-15 Hz
    float bp = biquad(SOS[1], s->z2, biquad(SOS[0], s->z1, x));
    uint32_t n = s->n++;
    s->x_ring[n % PT_RING] = x;
    // 2. derivative (Pan-Tompkins 5-point), 3. square
    memmove(s->bp_hist, s->bp_hist + 1, 4 * sizeof(float));
    s->bp_hist[4] = bp;
    float d = (2 * s->bp_hist[4] + s->bp_hist[3] - s->bp_hist[1] - 2 * s->bp_hist[0]) * (PT_FS / 8.0f);
    memmove(s->d_hist, s->d_hist + 1, 26 * sizeof(float));
    s->d_hist[26] = fabsf(d);
    float sq = d * d;
    // 4. moving-window integral over 150 ms
    s->mwi_sum += sq - s->sq_ring[n % MWI_N];
    s->sq_ring[n % MWI_N] = sq;
    float mwi = s->mwi_sum / MWI_N;

    // learning phase: initial signal and noise levels
    if (n < s->learn_end) {
        if (mwi > s->learn_max) s->learn_max = mwi;
        s->learn_sum += mwi;
        s->mwi_prev[0] = s->mwi_prev[1];
        s->mwi_prev[1] = mwi;
        if (n == s->learn_end - 1) {
            s->spki = 0.25f * s->learn_max;
            s->npki = 0.5f * s->learn_sum / LEARN;
            update_thresholds(s);
            s->learned = true;
        }
        return 0;
    }

    int found = 0;
    // peak of the MWI at n-1
    if (s->mwi_prev[1] > s->mwi_prev[0] && s->mwi_prev[1] >= mwi) {
        uint32_t idx = n - 1;
        float pk = s->mwi_prev[1];
        float slope = 0;
        for (int i = 0; i < 27; i++) slope = s->d_hist[i] > slope ? s->d_hist[i] : slope;
        bool refractory = s->last_qrs && idx - s->last_qrs < REFRACT;
        if (!refractory) {
            bool twave = s->last_qrs && idx - s->last_qrs < TWAVE && slope < 0.5f * s->last_qrs_slope;
            if (pk > s->thr1 && !twave) {
                found = accept(s, idx, pk, slope, false, out);
            } else {
                s->npki = 0.125f * pk + 0.875f * s->npki;
                update_thresholds(s);
                if (s->cand_n < PT_CAND) s->cand[s->cand_n++] = (pt_cand_t){idx, pk, slope};
            }
        }
    }
    // search-back: no beat for 1.66 x average RR -> best candidate above the lower threshold
    float rr = pt_rr_avg(s);
    if (!found && rr > 0 && s->last_qrs && (float)(n - s->last_qrs) > 1.66f * rr && s->cand_n) {
        int best = -1;
        for (int i = 0; i < s->cand_n; i++) {
            if (s->cand[i].mwi > s->thr2 && s->cand[i].idx - s->last_qrs >= REFRACT &&
                (best < 0 || s->cand[i].mwi > s->cand[best].mwi)) best = i;
        }
        if (best >= 0 && n - s->cand[best].idx < PT_RING - LOCATE) {
            pt_cand_t c = s->cand[best];
            found = accept(s, c.idx, c.mwi, c.slope, true, out);
        } else {
            s->cand_n = 0;
        }
    }
    s->mwi_prev[0] = s->mwi_prev[1];
    s->mwi_prev[1] = mwi;
    return found;
}
