// Beat image stored in the node's "beats" flash partition. Written by generator/export_node.py.
// Plain C, no ESP-IDF headers, so it also builds on a PC (node_fw/test/host_test.c).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "ecg_packet.h"

#define BI_MAGIC     0x42474345u  // "ECGB"
#define BI_VERSION   1
#define BI_NAME_LEN  24

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t ver;
    uint16_t hdr_size;       // 64
    uint16_t n_presets;
    uint16_t beat_size;      // sizeof(bi_beat_t) = 196
    uint32_t n_beats;
    float    q_scale;        // int8 quantization used for the samples
    int8_t   q_zp;
    uint8_t  fmt;            // ECG_FMT_INT8
    uint16_t reserved;
    uint32_t payload_crc32;  // CRC-32 (zlib) of everything after the header
    uint32_t created_unix;
    uint8_t  pad[32];
} bi_header_t;

typedef struct __attribute__((packed)) {
    char     name[BI_NAME_LEN];  // NUL-terminated
    uint32_t first;              // index of the preset's first beat
    uint32_t count;
} bi_preset_t;

typedef struct __attribute__((packed)) {
    uint16_t record;
    uint32_t beat;
    uint8_t  label;
    uint16_t rr_ms;
    int8_t   s[ECG_N_SAMPLES];
} bi_beat_t;

_Static_assert(sizeof(bi_header_t) == 64, "bi_header_t must be 64 bytes");
_Static_assert(sizeof(bi_preset_t) == 32, "bi_preset_t must be 32 bytes");
_Static_assert(sizeof(bi_beat_t) == 196, "bi_beat_t must be 196 bytes");

typedef struct {
    const bi_header_t *hdr;
    const bi_preset_t *presets;
    const bi_beat_t   *beats;
    size_t             total_bytes;
} bi_image_t;

// Standard CRC-32 (same result as Python zlib.crc32).
uint32_t bi_crc32(const void *data, size_t len);

// Check an image at `base` (e.g. a memory-mapped partition of `size` bytes).
// Returns 0 and fills `img` if valid, else -1 with a reason in `err`.
int bi_open(const void *base, size_t size, bi_image_t *img, char *err, size_t errlen);

// Fill a wire-format v1 packet for one stored beat.
void bi_make_packet(const bi_beat_t *b, uint32_t seq, ecg_pkt_i8_t *out);
