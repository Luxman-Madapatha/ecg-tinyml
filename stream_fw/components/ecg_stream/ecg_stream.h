// Mode D raw-stream wire format v1: the ESP32-C5 sends raw 360 Hz ECG samples, the ESP32-S3 does
// filtering, R-peak detection, beat cutting and classification. Plain C, shared by both firmwares,
// the host test and (mirrored) tools/stream_frame.py.
//
// One data frame = 90 samples = 250 ms of signal, 212 bytes (ESP-NOW limit is 250).
// Little-endian, packed.
#pragma once
#include <stdint.h>

#define ES_MAGIC 0xEC5Du
#define ES_VERSION 1
#define ES_TYPE_DATA 1
#define ES_TYPE_NACK 2

#define ES_N 90          // samples per frame
#define ES_MAX_MARKS 4   // true R-peaks per frame (4 in 250 ms = 960 bpm, never reached)
#define ES_FS 360

// flags
#define ES_F_RETX 0x01     // this is a retransmission (answer to a NACK)
#define ES_F_RESTART 0x02  // record restarted at its first sample (start, loop or 'r' key)
#define ES_F_LEADOFF 0x04  // option B: an electrode is off (never set by the replay node)

typedef struct __attribute__((packed)) {
    uint8_t off;    // sample offset inside this frame (0..n-1)
    uint8_t label;  // AAMI class 0..4 = N S V F Q
} es_mark_t;

typedef struct __attribute__((packed)) {
    uint16_t magic;      // ES_MAGIC
    uint8_t  ver;        // ES_VERSION
    uint8_t  type;       // ES_TYPE_DATA
    uint32_t seq;        // frame counter, +1 per frame
    uint32_t first;      // stream index of samples[0]; continuous for the whole session (pause stops it)
    uint16_t record;     // MIT-BIH record number, 0 = synthetic
    uint16_t fs;         // 360
    uint16_t zero_code;  // ADC/record code for 0 mV
    uint16_t cpm_x10;    // codes per mV x 10
    uint8_t  n;          // samples in this frame (ES_N)
    uint8_t  flags;      // ES_F_*
    uint8_t  n_marks;    // valid entries in marks[]
    uint8_t  reserved;
    es_mark_t marks[ES_MAX_MARKS];  // ground truth: where the record's annotated beats are
    uint16_t s[ES_N];    // raw 12-bit codes
} es_frame_t;

// The hub asks the node to send frames seq .. seq+count-1 again.
typedef struct __attribute__((packed)) {
    uint16_t magic;  // ES_MAGIC
    uint8_t  ver;
    uint8_t  type;   // ES_TYPE_NACK
    uint32_t seq;
    uint8_t  count;
    uint8_t  reserved[3];
} es_nack_t;

_Static_assert(sizeof(es_frame_t) == 212, "es_frame_t must be 212 bytes");
_Static_assert(sizeof(es_nack_t) == 12, "es_nack_t must be 12 bytes");

static inline int es_frame_valid(const es_frame_t *f, int len)
{
    return len == (int)sizeof(es_frame_t) && f->magic == ES_MAGIC && f->ver == ES_VERSION &&
           f->type == ES_TYPE_DATA && f->n > 0 && f->n <= ES_N && f->n_marks <= ES_MAX_MARKS;
}
