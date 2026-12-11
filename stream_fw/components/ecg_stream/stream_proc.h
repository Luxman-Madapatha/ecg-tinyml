// S3-side processing of the raw stream: codes -> mV -> 0.5-40 Hz filter -> Pan-Tompkins R-peaks ->
// Kaggle-layout beats (187 x int8) -> classifier. Fed in order by stream_rx. Plain C, shared with the host test.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "beat_seg.h"
#include "ecg_filter.h"
#include "ecg_stream.h"
#include "pan_tompkins.h"
#include "rhythm.h"
#include "sqi.h"
#include "ble_proto.h"
#include "stream_rx.h"

// Event types, also the first letter of each serial line:
//   S record (re)start, P new patient (another record), K shadow model's class, M true beat, R detection, X classifier inputs, C classified beat, B beat samples,
//   G gap, A raw sample, H rhythm status (every 10 s), W rhythm / pattern / signal-quality alert,
//   Q signal-quality values of a 1 s block, T a beat's best template correlation (Q and T: key q, --q)
typedef struct {
    char type;
    uint32_t n;       // stream sample index
    int32_t a, b;     // M: label | R: search-back | G: length, action | A: code, filtered uV
                      // C: rr_ms, flag (0 '-', 1 '?' below the confidence floor, 2 '~' bad signal)
    float f;          // R: amplitude (mV) | C: confidence | T: correlation
    int8_t pred;      // C: predicted class, -1 = no classifier
    int32_t c, d;     // H: confident V and S calls in the last 60 s
    float g;          // H: share of large RR differences | W: value (pause s, run length, irregularity, bpm)
                      // (H: a = heart rate x10, b = state bits, f = RMSSD / mean RR;  W: a = RH_EV_* code)
    const bs_beat_t *beat;  // B, X and C: valid only during the callback
    const float *rr;        // X and C: the CLS_N_RR features given to the classifier (valid during the callback)
    uint8_t q;              // H: signal-quality reason bits of the current bad stretch (0 = good)
    const sq_block_t *blk;  // Q: the block (valid only during the callback)
} sp_event_t;

typedef void (*sp_event_cb)(void *ctx, const sp_event_t *e);

// Confidence floor: an S or V call below this confidence is reported as unsure ('?' flag on the C line,
// white LED, not counted as an alarm); F calls are not floored. 0 = off.
// Chosen on the validation records with training/13_conf_check.py.
#ifndef SP_CONF_FLOOR
#define SP_CONF_FLOOR 0.50f
#endif

#define SP_HOLD 6      // beats waiting for the next R-peak (post-RR)
#define SP_RHIST 16    // recent R-peaks, stream indices
#define SP_PRE 10      // pre-RR history for the local mean
#define SP_SQ_PRE 90   // a beat's signal-quality window: 0.25 s before its R-peak ...
#define SP_SQ_POST 216 // ... to 0.6 s after
#define SP_RELEARN_S 8 // no R-peak for this long in QRS-sized signal: the detector learns its levels again
                       // (4 s fired inside real pauses of record 232 and cost 2 of 119 pauses; MIT-BIH pauses are < 7 s)

typedef struct {
    ef_state_t filt;
    pt_state_t pt;
    bs_state_t bs;
    uint32_t n;            // stream index of the next sample
    float last_code;
    bool have_last;
    float dc0;             // first sample after a reset, removed so the filter starts without a step
    bool dc_set;
    float zero, cpm;
    uint16_t record;
    bool have_record;      // a frame has set record (a later frame with another record = a new patient)
    uint32_t patients;     // record changes seen (node record library, keys n / m / digits)
    bool raw_on;
    bool rf_on;          // shadow model (rf_shadow.h): classify every beat a second time, K lines (hub key k)
    uint32_t rf_n, rf_agree;            // beats seen by both models, and how many got the same class
    uint32_t rf_alarm, rf_alarm_agree;  // CNN alarm calls (S / V / F), and how many the forest confirmed
    int rf_last;         // the shadow model's class for the last beat (-1 = none)
    bool x_on;           // emit X lines (classifier inputs) for the PC check (key x on the hub)
    float conf_floor;    // see SP_CONF_FLOOR (key u on the hub cycles it)
    bool q_on;           // emit Q and T lines (signal-quality values) for training/15_sqi_check.py (key q)
    bool sq_on;          // use the signal quality (beats in bad signal get '~' and do not count); default on
    sq_state_t sq;       // signal quality (feature 4)
    bool frame_lo;       // the frame being processed carries ES_F_LEADOFF
    uint32_t last_cls_r; // R-peak of the last classified beat (for the pause check), 0 = none since reset
    uint32_t noisy;      // beats classified in bad signal
    uint32_t relearn_n, relearns;  // detector re-learning (see SP_RELEARN_S)
    uint32_t relearn_s;            // SP_RELEARN_S, 0 = never
    int last_cls, last_flag;       // the last classified beat (feature 5 status): class or -1, flag 0 / 1 / 2
    bs_beat_t held[SP_HOLD];   // cut beats waiting for the next R-peak, oldest first
    int held_n;
    uint32_t rhist[SP_RHIST];  // recent R-peaks (stream index), ring
    int rh_n;
    float pre_hist[SP_PRE];    // pre-RR [s] of the last classified beats, ring
    int pre_n;
    rh_state_t rh;             // rhythm monitor (heart rate, irregular rhythm, pauses, V runs)
    uint32_t h_last;           // stream index of the last H line
    uint32_t unsure;           // S/V/F calls below the confidence floor
    struct { uint32_t samples, interp, dets, beats, classified, resets; } st;
    sp_event_cb cb;
    void *ctx;
} sp_state_t;

void sp_init(sp_state_t *s, sp_event_cb cb, void *ctx);
void sp_reset_detector(sp_state_t *s);  // forget filter, detector and beat history (key r, long gaps)
void sp_flush(sp_state_t *s);           // classify beats still waiting for a next R-peak (end of record)
void sp_frame(sp_state_t *s, const es_frame_t *f);
void sp_gap(sp_state_t *s, uint32_t first_missing, uint32_t n_missing, int action, uint16_t next_code);
void sp_resync(sp_state_t *s, uint32_t first);  // stream (re)started at this index

// Text lines shared by the hub firmware and the host test (no trailing newline). Returns the length.
int sp_format(char *buf, size_t len, const sp_event_t *e);
int sp_format_beat_hex(char *buf, size_t len, const bs_beat_t *b);  // B line
// X line: classifier inputs  X,n,n_valid,pre_s,post_s,pre_local,post_local,<187 bytes hex>
int sp_format_x(char *buf, size_t len, uint32_t n, const bs_beat_t *b, const float *rr);
// Q line: Q,n,raw,bad,reason,pp_raw,ypp,hf,qrs,hf_r,pp_r,rail_n,c0,c1,c2,c3   (raw / reason: letters, '-' = none)
int sp_format_q(char *buf, size_t len, const sq_block_t *b);
// Feature 5: the status fields known to the processing (flags, alerts: the caller's)
void sp_status(const sp_state_t *s, bp_status_t *o);
void sp_models(const sp_state_t *s, bp_models_t *m);  // the three models, for the hotspot page
int sp_format_stat(char *buf, size_t len, double t_s, const sr_stats_t *r, const sp_state_t *p, uint32_t qdrop);
