#include "stream_tx.h"
#include <stddef.h>
#include <string.h>

void st_init(st_state_t *s, const ai_image_t *img)
{
    memset(s, 0, sizeof *s);
    s->img = img;
    ai_reader_reset(&s->rd, img);
    s->restart_next = true;
}

void st_set_image(st_state_t *s, const ai_image_t *img)
{
    s->img = img;
    s->fault = ST_FAULT_NONE;
    s->fault_left = 0;
    st_restart(s);
}

void st_fault(st_state_t *s, int fault, float seconds)
{
    s->fault = fault;
    s->fault_left = fault ? (uint32_t)(seconds * ES_FS) : 0;
    if (!s->rng) s->rng = 0x9E3779B9u;
}

const char *st_fault_name(int fault)
{
    static const char *N[] = {"none", "flat", "leadoff", "noise", "clip"};
    return fault >= 0 && fault <= ST_FAULT_CLIP ? N[fault] : "?";
}

static float urand(st_state_t *s)  // -0.5 .. 0.5
{
    s->rng ^= s->rng << 13;
    s->rng ^= s->rng >> 17;
    s->rng ^= s->rng << 5;
    return (s->rng >> 8) * (1.0f / 16777216.0f) - 0.5f;
}

// the record's code with the current test fault applied
static uint16_t apply_fault(st_state_t *s, es_frame_t *f, uint16_t c)
{
    const ai_header_t *h = s->img->hdr;
    float cpm = h->codes_per_mv, v = c;
    switch (s->fault) {
    case ST_FAULT_FLAT:  // amplifier on, no electrode signal: mid-scale with 1 code of noise
        v = h->zero_code + 2.0f * urand(s);
        break;
    case ST_FAULT_LEADOFF:  // an AD8232 output runs to the rail when an electrode comes off
        v = 4095;
        f->flags |= ES_F_LEADOFF;
        break;
    case ST_FAULT_NOISE: {  // electrode motion (slow wander, about 1 mV) + muscle noise (about 0.3 mV RMS)
        float g = urand(s) + urand(s) + urand(s) + urand(s);  // ~ normal, SD 0.58
        s->wander += 0.02f * (8.0f * urand(s) - s->wander);
        s->emg = 0.5f * s->emg + 0.6f * g;
        v = c + (s->wander * 3.0f + s->emg) * cpm;
        break;
    }
    case ST_FAULT_CLIP:  // gain x 4 around mid-scale
        v = h->zero_code + 4.0f * ((float)c - h->zero_code);
        break;
    default: return c;
    }
    if (--s->fault_left == 0) s->fault = ST_FAULT_NONE;
    return (uint16_t)(v < 0 ? 0 : v > 4095 ? 4095 : v + 0.5f);
}

void st_restart(st_state_t *s)
{
    s->pos = 0;
    s->mark_i = 0;
    ai_reader_reset(&s->rd, s->img);
    s->restart_next = true;
}

bool st_add_sample(st_state_t *s, es_frame_t *f, uint16_t *code, int *label)
{
    const ai_header_t *h = s->img->hdr;
    if (f->n == 0) {
        memset(f, 0, offsetof(es_frame_t, s));
        f->magic = ES_MAGIC;
        f->ver = ES_VERSION;
        f->type = ES_TYPE_DATA;
        f->seq = s->seq++;
        f->first = s->first;
        f->record = h->record;
        f->fs = h->fs;
        f->zero_code = h->zero_code;
        f->cpm_x10 = (uint16_t)(h->codes_per_mv * 10.0f + 0.5f);
        if (s->restart_next) f->flags |= ES_F_RESTART;
        s->restart_next = false;
    }
    uint16_t c = apply_fault(s, f, ai_reader_next(&s->rd));
    int lab = -1;
    while (s->mark_i < h->n_marks && s->img->marks[s->mark_i].sample <= s->pos) {
        if (s->img->marks[s->mark_i].sample == s->pos) lab = s->img->marks[s->mark_i].label;
        s->mark_i++;
    }
    if (lab >= 0 && f->n_marks < ES_MAX_MARKS) {
        f->marks[f->n_marks].off = f->n;
        f->marks[f->n_marks].label = (uint8_t)lab;
        f->n_marks++;
    }
    f->s[f->n++] = c;
    s->first++;
    *code = c;
    *label = lab;
    if (++s->pos >= h->n_samples) {  // end of the record: close this frame, start the next pass
        s->loops++;
        st_restart(s);
        return true;
    }
    return f->n >= ES_N;
}
