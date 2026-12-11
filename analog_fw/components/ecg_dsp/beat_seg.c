#include "beat_seg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FS_IN 360.0f
#define FS_OUT 125.0f
#define STEP (FS_IN / FS_OUT)  // 2.88 input samples per output sample

void bs_init(bs_state_t *s) { memset(s, 0, sizeof *s); }

void bs_push(bs_state_t *s, float x) { s->ring[s->n++ % BS_RING] = x; }

static int cmpf(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static float median_rr(const bs_state_t *s)
{
    int n = s->rr_n < 10 ? s->rr_n : 10;
    if (n == 0) return 0.8f * FS_IN;  // 75 bpm until two beats are known
    float t[10];
    memcpy(t, s->rr, n * sizeof(float));
    qsort(t, n, sizeof(float), cmpf);
    return n % 2 ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]);
}

void bs_add_r(bs_state_t *s, uint32_t r)
{
    uint16_t rr_ms = 0;
    if (s->last_r && r > s->last_r) {
        float rr = (float)(r - s->last_r);
        s->rr[s->rr_n % 10] = rr;
        s->rr_n++;
        rr_ms = (uint16_t)lroundf(rr * 1000.0f / FS_IN);
    }
    s->last_r = r;
    if (s->pend_n < BS_PENDING) {
        s->pending[s->pend_n] = r;
        s->pend_rr[s->pend_n] = rr_ms;
        s->pend_n++;
    }
}

bool bs_pop(bs_state_t *s, bs_beat_t *out)
{
    if (s->pend_n == 0) return false;
    uint32_t r = s->pending[0];
    int len = (int)lroundf(1.2f * median_rr(s) * FS_OUT / FS_IN);
    if (len > ECG_N_SAMPLES) len = ECG_N_SAMPLES;
    if (len < 8) len = 8;
    float need = r + (len - 1) * STEP + 2;
    if ((float)s->n < need) return false;            // wait for more samples
    uint16_t rr_ms = s->pend_rr[0];
    memmove(s->pending, s->pending + 1, (s->pend_n - 1) * sizeof(uint32_t));
    memmove(s->pend_rr, s->pend_rr + 1, (s->pend_n - 1) * sizeof(uint16_t));
    s->pend_n--;
    if (s->n - r > BS_RING - 4) return bs_pop(s, out);  // too old, history gone

    float v[ECG_N_SAMPLES], lo = 1e30f, hi = -1e30f;
    for (int k = 0; k < len; k++) {                  // linear interpolation 360 -> 125 Hz
        float t = r + k * STEP;
        uint32_t i = (uint32_t)t;
        float f = t - i;
        float a = s->ring[i % BS_RING], b = s->ring[(i + 1) % BS_RING];
        v[k] = a + f * (b - a);
        lo = v[k] < lo ? v[k] : lo;
        hi = v[k] > hi ? v[k] : hi;
    }
    float span = hi - lo > 1e-6f ? hi - lo : 1.0f;
    ecg_pkt_i8_t *p = &out->pkt;
    memset(p, 0, sizeof *p);
    p->hdr.magic = ECG_MAGIC;
    p->hdr.ver = ECG_VERSION;
    p->hdr.seq = s->seq++;
    p->hdr.record = BS_RECORD_LIVE;
    p->hdr.beat = r;
    p->hdr.label = 0;                                // unknown on the device; the PC attaches the true label
    p->hdr.rr_ms = rr_ms;
    p->hdr.fmt = ECG_FMT_INT8;
    for (int k = 0; k < ECG_N_SAMPLES; k++) {        // q = round(x * 255) - 128, zero padding = 0.0
        float x = k < len ? (v[k] - lo) / span : 0.0f;
        int q = (int)lroundf(x * 255.0f) - 128;
        p->s[k] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
    }
    out->n_valid = (uint8_t)len;
    out->r = r;
    return true;
}
