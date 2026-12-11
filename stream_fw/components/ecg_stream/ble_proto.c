#include "ble_proto.h"
#include <math.h>
#include <string.h>

static void put16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put32(uint8_t *p, uint32_t v)
{
    put16(p, v);
    put16(p + 2, v >> 16);
}

static uint32_t clampu(float v, uint32_t hi)
{
    if (!(v > 0)) return 0;  // also NaN
    long r = lrintf(v);
    return r > (long)hi ? hi : (uint32_t)r;
}

int bp_pack_status(uint8_t o[BP_STATUS_LEN], const bp_status_t *s)
{
    memset(o, 0, BP_STATUS_LEN);
    o[0] = BP_VERSION;
    o[1] = s->flags;
    put16(o + 2, clampu(s->hr_bpm * 10.0f, 65535));
    o[4] = s->rhythm;
    o[5] = s->sq;
    o[6] = (uint8_t)clampu((float)s->v_60, 255);
    o[7] = (uint8_t)clampu((float)s->s_60, 255);
    put16(o + 8, clampu(s->nrmssd * 1000.0f, 65535));
    o[10] = (uint8_t)clampu(s->pdiff * 100.0f, 255);
    o[11] = (uint8_t)(((s->last_cls >= 0 && s->last_cls <= 4) ? s->last_cls : 7) | ((s->last_flag & 3) << 3));
    put32(o + 12, s->n);
    put16(o + 16, s->beats & 0xFFFF);
    put16(o + 18, s->alerts & 0xFFFF);
    return BP_STATUS_LEN;
}

int bp_pack_alert(uint8_t o[BP_ALERT_LEN], int ev, float value, uint8_t sq, uint8_t rhythm, uint32_t n)
{
    o[0] = BP_VERSION;
    o[1] = (uint8_t)ev;
    o[2] = sq;
    o[3] = rhythm;
    put32(o + 4, n);
    put32(o + 8, (uint32_t)(int32_t)lrintf(value * 100.0f));
    return BP_ALERT_LEN;
}

int bp_pack_beat(uint8_t o[BP_BEAT_LEN], int cls, int flag, float conf, uint32_t n, int rr_ms)
{
    return bp_pack_beat_rf(o, cls, flag, conf, n, rr_ms, -1);
}

int bp_pack_models(uint8_t o[BP_MODELS_LEN], const bp_models_t *m)
{
    o[0] = BP_VERSION;
    o[1] = m->flags;
    o[2] = m->rf_trees;
    o[3] = (uint8_t)clampu(m->af_p * 255.0f, 255);
    put16(o + 4, clampu(m->agree * 1000.0f, 1000));
    put16(o + 6, clampu(m->alarms_confirmed * 1000.0f, 1000));
    put16(o + 8, m->cnn_alarms & 0xFFFF);
    put16(o + 10, m->rf_beats & 0xFFFF);
    put32(o + 12, m->n);
    return BP_MODELS_LEN;
}

int bp_pack_beat_rf(uint8_t o[BP_BEAT_LEN], int cls, int flag, float conf, uint32_t n, int rr_ms, int rf_cls)
{
    o[0] = BP_VERSION;
    o[1] = (uint8_t)(cls >= 0 && cls <= 4 ? cls : 255);
    o[2] = (uint8_t)((flag & 3) | ((rf_cls >= 0 && rf_cls <= 4 ? rf_cls : 7) << 4));
    o[3] = (uint8_t)clampu(conf * 100.0f, 100);
    put32(o + 4, n);
    put16(o + 8, rr_ms < 0 ? 0 : rr_ms > 65535 ? 65535 : (uint32_t)rr_ms);
    return BP_BEAT_LEN;
}
