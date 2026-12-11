// Cuts Kaggle-layout beats (125 Hz, 187 samples, start at R, 1.2 x local median RR, min-max 0..1,
// zero-padded) from a 360 Hz stream, and packs them in the Mode A/B wire format.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "ecg_packet.h"

#define BS_RING 2048       // 5.7 s of 360 Hz history
#define BS_PENDING 8
#define BS_RECORD_LIVE 0xFFFF  // record field for beats from the live analog chain (label unknown)

typedef struct {
    float ring[BS_RING];
    uint32_t n;                 // samples pushed
    uint32_t pending[BS_PENDING];
    uint16_t pend_rr[BS_PENDING];
    int pend_n;
    float rr[10];               // recent RR in samples
    int rr_n;
    uint32_t last_r;
    uint32_t seq;
} bs_state_t;

typedef struct { ecg_pkt_i8_t pkt; uint8_t n_valid; uint32_t r; } bs_beat_t;

void bs_init(bs_state_t *s);
void bs_push(bs_state_t *s, float x);                 // one 360 Hz sample
void bs_add_r(bs_state_t *s, uint32_t r);             // a detected R-peak (sample index)
bool bs_pop(bs_state_t *s, bs_beat_t *out);           // a finished beat, once enough samples arrived
