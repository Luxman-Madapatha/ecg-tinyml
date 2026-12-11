// Node side: builds raw-stream frames, one sample at a time, from the Mode C record image
// (generator/export_analog.py -> ecg_record.bin, or one record of generator/export_library.py -> ecg_library.bin). Plain C, shared by the C5 firmware and the host test.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "analog_image.h"
#include "ecg_stream.h"

// Test faults the node can put into the stream (keys on the C5: f flat, e electrode off, z noise, c clipping),
// to check the hub's signal-quality alerts on the bench. The record keeps playing underneath.
enum { ST_FAULT_NONE = 0, ST_FAULT_FLAT, ST_FAULT_LEADOFF, ST_FAULT_NOISE, ST_FAULT_CLIP };

typedef struct {
    const ai_image_t *img;
    ai_reader_t rd;      // reads the record's samples (raw or packed image)
    int fault;           // ST_FAULT_*
    uint32_t fault_left; // samples of fault still to send
    uint32_t rng;        // noise generator
    float wander, emg;   // noise state (mV)
    uint32_t pos;      // next sample of the record
    uint32_t mark_i;   // next annotation mark
    uint32_t first;    // stream index of the next sample (never goes back)
    uint32_t seq;      // next frame number
    uint32_t loops;    // completed passes through the record
    bool restart_next; // flag the next frame ES_F_RESTART
} st_state_t;

void st_init(st_state_t *s, const ai_image_t *img);
void st_restart(st_state_t *s);  // back to the record's first sample (at a frame boundary)
// Switch to another record (at a frame boundary): plays it from its first sample, flagged as a restart.
// The stream index (first) and frame numbers keep counting, so the hub sees no gap.
void st_set_image(st_state_t *s, const ai_image_t *img);
void st_fault(st_state_t *s, int fault, float seconds);  // start a test fault (ST_FAULT_NONE stops it)
const char *st_fault_name(int fault);
// Append the next record sample to *f (starting a new frame when f->n == 0).
// *code / *label: the sample and, if a true beat is here, its class (else -1).
// Returns true when the frame is complete (90 samples, or the record ended).
bool st_add_sample(st_state_t *s, es_frame_t *f, uint16_t *code, int *label);
