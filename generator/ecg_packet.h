// Beat packet wire format v1 — must stay in sync with generator/packet.py.
// Little-endian, packed. ESP32 / ESP32-S3 are little-endian, so no byte swapping is needed.
#pragma once
#include <stdint.h>

#define ECG_MAGIC      0xEC67
#define ECG_VERSION    1
#define ECG_N_SAMPLES  187

enum { ECG_FMT_INT8 = 0, ECG_FMT_F32 = 1 };
enum { ECG_LABEL_N = 0, ECG_LABEL_S, ECG_LABEL_V, ECG_LABEL_F, ECG_LABEL_Q };

typedef struct __attribute__((packed)) {
    uint16_t magic;
    uint8_t  ver;
    uint32_t seq;
    uint16_t record;   // 0 = synthetic
    uint32_t beat;
    uint8_t  label;    // ECG_LABEL_*
    uint16_t rr_ms;    // RR to previous beat, 0 = unknown
    uint8_t  fmt;      // ECG_FMT_*
} ecg_hdr_t;

typedef struct __attribute__((packed)) {
    ecg_hdr_t hdr;
    int8_t    s[ECG_N_SAMPLES];  // q = round(x / scale) + zero_point, x in 0..1
} ecg_pkt_i8_t;

_Static_assert(sizeof(ecg_hdr_t) == 17, "ecg_hdr_t must be 17 bytes");
_Static_assert(sizeof(ecg_pkt_i8_t) == 204, "ecg_pkt_i8_t must be 204 bytes");

// Validate a received buffer; copy it into an ecg_pkt_i8_t with memcpy (fields are unaligned).
static inline int ecg_pkt_valid(const ecg_pkt_i8_t *p, int len) {
    return len == (int)sizeof(ecg_pkt_i8_t) && p->hdr.magic == ECG_MAGIC &&
           p->hdr.ver == ECG_VERSION && p->hdr.fmt == ECG_FMT_INT8 && p->hdr.label <= ECG_LABEL_Q;
}
