#include "sqi.h"
#include <math.h>
#include <string.h>

void sq_default_config(sq_config_t *c)
{
    c->flat_mv = 0.04f;
    c->rail = 4;
    c->leadoff_n = SQ_BLOCK / 2;
    // chosen on DS1 + NSTDB noise with training/15_sqi_check.py --tune (9 Dec, wide grid; DS2 scored once)
    c->clip_n = 10;
    c->hf_ratio = 0.2f;
    c->pp_ratio = 99.0f;   // artefact check off: on DS1 it flagged clean time faster than it flagged noise
    c->corr_min = 0.7f;
    c->bad_beats = 2;
    c->hold = 2;
}

static void start_block(sq_state_t *s, uint32_t blk)
{
    s->blk = blk;
    s->cnt = s->rail_n = 0;
    s->rmin = s->ymin = 1e9f;
    s->rmax = s->ymax = -1e9f;
    s->d2ss = 0;
    s->d2n = 0;
    s->lo_flag = false;
}

void sq_reset(sq_state_t *s)
{
    s->started = false;
    s->cnt = 0;
}

void sq_init(sq_state_t *s, const sq_config_t *c)
{
    memset(s, 0, sizeof *s);
    if (c) s->cfg = *c;
    else sq_default_config(&s->cfg);
    for (int i = 0; i < SQ_LAST; i++) s->corr[i] = -1;
    for (int i = 0; i < SQ_HIST; i++) s->hist_blk[i] = UINT32_MAX;
}

void sq_reason_str(uint8_t reason, char out[8])
{
    static const char L[] = "LFCNAB";
    int k = 0;
    for (int i = 0; i < 6; i++)
        if (reason & (1 << i)) out[k++] = L[i];
    if (!k) out[k++] = '-';
    out[k] = 0;
}

static float median8(const float *a, int n)
{
    float t[SQ_QRS];
    memcpy(t, a, n * sizeof *t);
    for (int i = 1; i < n; i++)  // insertion sort, n <= 8
        for (int j = i; j > 0 && t[j] < t[j - 1]; j--) {
            float x = t[j];
            t[j] = t[j - 1];
            t[j - 1] = x;
        }
    return n % 2 ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]);
}

void sq_detection(sq_state_t *s, float amp)
{
    // the reference learns only from detections right after a block that looked clean by fixed, generous
    // limits (no sample at a rail, not flat, peak-to-peak under 2.5 x the reference): noise must not raise it, and the
    // limits do not depend on the tuned thresholds
    if (s->have_last) {
        const sq_block_t *b = &s->last;
        if ((b->raw & (SQ_LEADOFF | SQ_FLAT)) || b->rail_n > 0) return;  // fixed: not the tuned clip_n
        if (s->qrs > 0 && b->ypp > 2.5f * s->qrs) return;
    }
    if (amp <= 0) return;
    s->amp[s->amp_n++ % SQ_QRS] = amp;
    if (s->amp_n >= 2 * SQ_QRS) s->amp_n -= SQ_QRS;
    int m = s->amp_n < SQ_QRS ? s->amp_n : SQ_QRS;
    if (m >= 4) s->qrs = median8(s->amp, m);
}

float sq_beat(sq_state_t *s, const int8_t *beat, int n_valid)
{
    int L = n_valid < SQ_TLEN ? n_valid : SQ_TLEN;
    if (L < 24) return 1.0f;  // too short to judge
    float b[SQ_TLEN], mb = 0;
    for (int i = 0; i < L; i++) {
        b[i] = beat[i];
        mb += b[i];
    }
    mb /= L;
    float sbb = 0;
    for (int i = 0; i < L; i++) sbb += (b[i] - mb) * (b[i] - mb);
    float best = -1;
    int bi = -1;
    for (int k = 0; k < SQ_TMPL; k++) {
        if (!s->tvalid[k]) continue;
        const float *t = s->tmpl[k];
        float mt = 0;
        for (int i = 0; i < L; i++) mt += t[i];
        mt /= L;
        float stt = 0, sbt = 0;
        for (int i = 0; i < L; i++) {
            stt += (t[i] - mt) * (t[i] - mt);
            sbt += (b[i] - mb) * (t[i] - mt);
        }
        float r = sbb > 0 && stt > 0 ? sbt / sqrtf(sbb * stt) : 0;
        if (r > best) {
            best = r;
            bi = k;
        }
    }
    if (bi >= 0 && best >= 0.9f) {  // same shape: follow slow changes
        for (int i = 0; i < L; i++) s->tmpl[bi][i] += 0.125f * (b[i] - s->tmpl[bi][i]);
        if (s->tcount[bi] < 255) s->tcount[bi]++;
    } else if (bi < 0 || best < 0.8f) {  // a new shape: replaces the least used one
        int r = 0;
        for (int k = 0; k < SQ_TMPL; k++) {
            if (!s->tvalid[k]) {
                r = k;
                break;
            }
            if (s->tcount[k] < s->tcount[r]) r = k;
        }
        for (int i = 0; i < SQ_TLEN; i++) s->tmpl[r][i] = i < L ? b[i] : b[L - 1];
        s->tvalid[r] = true;
        s->tcount[r] = 1;
    }
    if (++s->nbeats % 64 == 0)  // ageing: shapes not seen for a while can be replaced
        for (int k = 0; k < SQ_TMPL; k++) s->tcount[k] = (uint8_t)((s->tcount[k] + 1) / 2);
    if (bi < 0) best = 1.0f;  // the very first beat
    memmove(&s->corr[1], &s->corr[0], (SQ_LAST - 1) * sizeof s->corr[0]);
    s->corr[0] = best;
    return best;
}

static void decide(sq_state_t *s, sq_block_t *o)
{
    const sq_config_t *c = &s->cfg;
    memset(o, 0, sizeof *o);
    o->n = s->blk * SQ_BLOCK;
    o->pp_raw = s->rmax - s->rmin;
    o->ypp = s->ymax - s->ymin;
    o->hf = s->d2n ? (float)sqrt(s->d2ss / s->d2n) : 0;
    o->qrs = s->qrs;
    o->hf_r = s->qrs > 0 ? o->hf / s->qrs : 0;
    o->pp_r = s->qrs > 0 ? o->ypp / s->qrs : 0;
    o->rail_n = s->rail_n;
    memcpy(o->corr, s->corr, sizeof o->corr);

    uint8_t f = 0;
    if (s->lo_flag || s->rail_n >= c->leadoff_n) f |= SQ_LEADOFF;
    else if (s->rail_n >= c->clip_n) f |= SQ_CLIP;
    bool prev = s->have_last && s->last_blk + 1 == s->blk;
    if (o->pp_raw < c->flat_mv && prev && s->last.pp_raw < c->flat_mv) f |= SQ_FLAT;
    if (o->hf_r > c->hf_ratio) f |= SQ_NOISE;
    if (o->pp_r > c->pp_ratio) f |= SQ_ARTEFACT;
    int odd = 0;
    for (int i = 0; i < SQ_LAST; i++) odd += s->corr[i] >= -0.5f && s->corr[i] < c->corr_min;
    if (odd >= c->bad_beats) f |= SQ_BEATS;
    o->raw = f;

    bool was = s->bad;
    if (f) {
        s->bad = true;
        s->reason |= f;
        s->good_run = 0;
    } else if (s->bad && ++s->good_run >= c->hold) {
        s->bad = false;
    }
    o->bad = s->bad || f;  // the block that ends a stretch is good
    o->reason = s->reason;
    if (!s->bad) s->reason = 0;
    o->changed = was != s->bad;
    s->hist[s->blk % SQ_HIST] = (uint8_t)(f | (o->bad ? 0x80 : 0));
    s->hist_blk[s->blk % SQ_HIST] = s->blk;
    s->blocks++;
    s->bad_blocks += o->bad;
    s->last = *o;
    s->last_blk = s->blk;
    s->have_last = true;
}

bool sq_sample(sq_state_t *s, uint32_t n, uint16_t code, float x, float y, bool leadoff, sq_block_t *out)
{
    uint32_t blk = n / SQ_BLOCK;
    bool done = false;
    if (!s->started) {
        start_block(s, blk);
        s->started = true;
    } else if (blk != s->blk) {
        if (s->cnt >= SQ_BLOCK / 2) {  // a block cut short by a stream jump is not judged
            decide(s, out);
            done = true;
        }
        start_block(s, blk);
    }
    s->cnt++;
    if (x < s->rmin) s->rmin = x;
    if (x > s->rmax) s->rmax = x;
    if (y < s->ymin) s->ymin = y;
    if (y > s->ymax) s->ymax = y;
    if (code <= s->cfg.rail || code >= 4095 - s->cfg.rail) s->rail_n++;
    if (leadoff) s->lo_flag = true;
    if (s->cnt >= 3) {
        float d2 = x - 2 * s->x1 + s->x2;
        s->d2ss += (double)d2 * d2;
        s->d2n++;
    }
    s->x2 = s->x1;
    s->x1 = x;
    return done;
}

bool sq_decided(const sq_state_t *s, uint32_t n) { return !s->started || n / SQ_BLOCK < s->blk; }

bool sq_bad_between(const sq_state_t *s, uint32_t a, uint32_t b)
{
    if (b < a) return false;
    uint32_t b0 = a / SQ_BLOCK, b1 = b / SQ_BLOCK;
    if (b1 - b0 >= SQ_HIST) return true;  // longer than the history: the signal cannot be vouched for
    for (uint32_t k = b0; k <= b1; k++)
        if (s->hist_blk[k % SQ_HIST] == k && (s->hist[k % SQ_HIST] & 0x80)) return true;
    return false;
}
