// Causal Pan-Tompkins QRS detector for 360 Hz input, one sample at a time.
// Plain C (no ESP-IDF), so the same code runs on the ESP32-S3 and in node_fw-style host tests.
// Based on Pan & Tompkins, IEEE Trans. Biomed. Eng. 32(3), 1985, adapted to 360 Hz.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define PT_FS 360
#define PT_RING 256  // band-passed history kept for locating the R-peak (0.71 s)
#define PT_CAND 32   // candidate peaks kept for search-back

typedef struct { uint32_t idx; float mwi; float slope; } pt_cand_t;

typedef struct {
    // filters
    float z1[2], z2[2];      // biquad states (direct form II transposed)
    float bp_hist[5];        // last 5 band-passed samples for the derivative
    float d_hist[27];        // last 75 ms of |derivative| for slope at a peak
    float sq_ring[54];       // 150 ms moving window
    float mwi_sum;
    float mwi_prev[2];
    float x_ring[PT_RING];   // input signal, for locating the R-peak
    uint32_t n;              // samples processed
    // decision state
    float spki, npki, thr1, thr2;
    float learn_max, learn_sum;
    uint32_t last_qrs;       // MWI index of the last QRS
    float last_qrs_slope;
    float rr[8];
    int rr_n;
    pt_cand_t cand[PT_CAND];
    int cand_n;
    bool learned;
    uint32_t learn_end;      // learning phase runs while n < learn_end (2 s after start or pt_relearn)
} pt_state_t;

// Detection: r = sample index of the R-peak (input sample counter), amp = its deviation from the local baseline.
typedef struct { uint32_t r; float amp; bool searchback; } pt_beat_t;

void pt_init(pt_state_t *s);
// Feed one sample (any units, e.g. raw ADC counts). Returns the number of beats written to out (0 or 1).
int pt_process(pt_state_t *s, float x, pt_beat_t *out);
// Learn the signal and noise levels again over the next 2 s (no detections meanwhile): after the thresholds
// were pushed up by an artefact and no beat has been found since.
void pt_relearn(pt_state_t *s);
// Average RR in samples (0 until two beats are known).
float pt_rr_avg(const pt_state_t *s);
