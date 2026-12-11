// Section 3, feature 5: the hub's status over Bluetooth LE, as small binary packets. Plain C, shared by the hub
// (hub/main/ble_out.c sends them), the PC host test (host_stream --ble prints them as BLE lines) and the decoders
// (stream_fw/tools/ble_proto.py, stream_fw/tools/ble_viewer.html). Little-endian, every packet starts with BP_VERSION.
//
// GATT service BP_SVC_UUID with three characteristics (read + notify):
//   status  20 B, once a second:   what a screen shows (heart rate, rhythm, ectopy counts, signal quality)
//   alert   12 B, on every W line:  AF / brady / tachy start and end, pause, V run, frequent V / S, bad signal
//   beat    10 B, every beat:       class, confidence, flag, RR (optional, for a live beat strip)
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define BP_VERSION 1
// 128-bit UUIDs as text (the web page and the PC logger use these); the hub has the same bytes in ble_out.c
#define BP_SVC_UUID    "6e4b0001-7a2c-4c8e-9b1d-ec6a11b0f001"
#define BP_STATUS_UUID "6e4b0002-7a2c-4c8e-9b1d-ec6a11b0f001"
#define BP_ALERT_UUID  "6e4b0003-7a2c-4c8e-9b1d-ec6a11b0f001"
#define BP_BEAT_UUID   "6e4b0004-7a2c-4c8e-9b1d-ec6a11b0f001"

#define BP_STATUS_LEN 20
#define BP_ALERT_LEN 12
#define BP_BEAT_LEN 10
#define BP_MODELS_LEN 16

// status flags
enum { BP_F_SQ_BAD = 1, BP_F_LIVE = 2, BP_F_MODEL = 4, BP_F_GATE = 8 };

typedef struct {
    uint8_t flags;        // BP_F_*
    float hr_bpm;         // 0 = not known yet
    uint8_t rhythm;       // rhythm.h state bits: RH_AF, RH_BRADY, RH_TACHY, RH_VFREQ, RH_SFREQ
    uint8_t sq;           // sqi.h reason bits of the current bad stretch (0 = good)
    int v_60, s_60;       // confident V / S calls in the last 60 s
    float nrmssd, pdiff;  // irregularity
    int last_cls;         // 0..4 = N S V F Q, -1 = none
    int last_flag;        // 0 ok, 1 below the confidence floor, 2 bad signal
    uint32_t n;           // stream sample index (360 Hz) the status refers to
    uint32_t beats, alerts;
} bp_status_t;

// status:  0 ver | 1 flags | 2 hr x10 (u16) | 4 rhythm bits | 5 sq bits | 6 V/60s | 7 S/60s | 8 nrmssd x1000 (u16)
//          | 10 pdiff x100 | 11 last beat: class (bits 0-2, 7 = none) + flag (bits 3-4) | 12 n (u32)
//          | 16 beats (u16, wraps) | 18 alerts (u16, wraps)
int bp_pack_status(uint8_t out[BP_STATUS_LEN], const bp_status_t *s);
// alert:   0 ver | 1 event (rhythm.h RH_EV_*) | 2 sq bits (SQ_START / SQ_END) | 3 rhythm bits after it | 4 n (u32)
//          | 8 value x100 (i32: pause s, run length, bpm, count in 60 s, irregularity)
int bp_pack_alert(uint8_t out[BP_ALERT_LEN], int ev, float value, uint8_t sq, uint8_t rhythm, uint32_t n);
// beat:    0 ver | 1 class (0..4, 255 = none) | 2 flag (bits 0-1: 0 ok, 1 unsure, 2 bad signal; bits 4-6: the shadow
//          model's class 0..4, 7 = none) | 3 confidence x100 | 4 n (u32) | 8 rr_ms (u16)
int bp_pack_beat(uint8_t out[BP_BEAT_LEN], int cls, int flag, float conf, uint32_t n, int rr_ms);
int bp_pack_beat_rf(uint8_t out[BP_BEAT_LEN], int cls, int flag, float conf, uint32_t n, int rr_ms, int rf_cls);

// models (hotspot page only, once a second): the three models working together
enum { BP_M_SHADOW_ON = 1, BP_M_RF = 2, BP_M_AF_ML_ON = 4, BP_M_AF_ML = 8, BP_M_CNN = 16, BP_M_RULE_IRR = 32,
       BP_M_ML_VALID = 64 };
typedef struct {
    uint8_t flags;          // BP_M_*
    uint8_t rf_trees;
    float af_p;             // learned rhythm model: probability of an irregular rhythm now (0..1)
    float agree;            // share of beats where CNN and shadow model agree (0..1)
    float alarms_confirmed; // share of CNN alarm calls (S, V, F) the shadow model confirmed (0..1)
    uint32_t cnn_alarms, rf_beats, n;
} bp_models_t;
// models:  0 ver | 1 flags | 2 rf trees | 3 af p x255 | 4 agree x1000 (u16) | 6 alarms confirmed x1000 (u16)
//          | 8 CNN alarm calls (u16, wraps) | 10 beats seen by both (u16, wraps) | 12 n (u32)
int bp_pack_models(uint8_t out[BP_MODELS_LEN], const bp_models_t *m);
