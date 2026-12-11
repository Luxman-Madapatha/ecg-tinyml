// Raw-stream receiver for the S3 hub: puts frames back in order, asks the node to resend missing ones
// (NACK), and decides what to do when a frame never arrives (interpolate a short gap, or reset the
// detector after a long one). Plain C: the hub firmware and the host test run the same code.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "ecg_stream.h"

#define SR_RING 32  // frames held (8 s): also the furthest a frame can be ahead before a resync

#define SR_GAP_INTERP 1
#define SR_GAP_RESET 2

typedef struct {
    int depth;               // give up on a missing frame once this many newer frames are held (default 3)
                             // and min_wait_ms has passed since it was missed
    uint32_t timeout_ms;     // ... or this long after it was first missed (default 1000)
    uint32_t interp_max;     // gaps of up to this many samples are interpolated, longer ones reset (default 90)
    bool nack_on;            // ask the node to resend missing frames
    uint32_t nack_retry_ms;  // repeat an unanswered request after this long (default 150)
    int nack_max;            // requests per missing frame (default 3)
    uint32_t min_wait_ms;    // with NACK on: wait at least this long for a resend before using depth (default 250)
} sr_config_t;

typedef struct {
    void (*on_frame)(void *ctx, const es_frame_t *f);  // next frame, in order
    // n_missing samples starting at first_missing will never arrive; next_code = first sample after them
    void (*on_gap)(void *ctx, uint32_t first_missing, uint32_t n_missing, int action, uint16_t next_code);
    void (*on_nack)(void *ctx, uint32_t seq, uint8_t count);  // send a resend request to the node
    void (*on_resync)(void *ctx, uint32_t seq, uint32_t first);  // stream started or the node rebooted
    void (*on_frame_status)(void *ctx, const es_frame_t *f, const char *status);  // ok dup late (verbose log)
    void *ctx;
} sr_callbacks_t;

typedef struct {
    uint32_t rx, dup, late, retx, bad;  // frames: received, duplicates, too late to use, resent copies, invalid
    uint32_t nacks, nack_frames;          // requests sent, frames asked for
    uint32_t gaps_interp, gaps_reset, samples_lost, resyncs, out_frames;
} sr_stats_t;

typedef struct {
    sr_config_t cfg;
    sr_callbacks_t cb;
    es_frame_t slot[SR_RING];
    bool have[SR_RING];
    uint32_t done_seq[SR_RING];  // seq last released from this slot (to tell a duplicate from a late frame)
    uint8_t done_kind[SR_RING];  // 1 = used, 2 = given up
    uint32_t miss_t0[SR_RING], nack_t[SR_RING];
    uint8_t nack_n[SR_RING];
    bool started;
    uint32_t next_seq, high_seq;  // next frame to release; newest frame held
    uint32_t next_first;          // stream index the next released sample must have
    sr_stats_t st;
} sr_state_t;

void sr_default_config(sr_config_t *c);
void sr_init(sr_state_t *s, const sr_config_t *cfg, const sr_callbacks_t *cb);
void sr_push(sr_state_t *s, const es_frame_t *f, uint32_t now_ms);  // one valid data frame
void sr_tick(sr_state_t *s, uint32_t now_ms);   // call every 10-50 ms: repeats NACKs, applies the timeout
void sr_flush(sr_state_t *s);                     // give up on everything pending (end of a host run)
