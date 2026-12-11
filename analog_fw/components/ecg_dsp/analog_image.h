// Continuous-ECG image for the Mode C player and the Mode D node, written by generator/export_analog.py
// (one record) or generator/export_library.py (several records). Plain C.
//
// One record ("ECGA"):   ai_header_t | samples | ai_mark_t marks[n_marks]
//   version 1: samples are u16 DAC codes, 2 bytes each (export_analog.py; the Mode C player needs this)
//   version 2: samples are packed, lossless, about 1 byte each: per sample an int8 difference from the
//              previous code (the first from zero_code), or the byte 0x80 followed by the u16 code
// Library ("ECGL"):       ai_lib_header_t | ai_lib_entry_t[n_records] | record images (any version)
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define AI_MAGIC 0x41474345u      // "ECGA"
#define AI_LIB_MAGIC 0x4C474345u  // "ECGL"
#define AI_VERSION 1              // raw u16 samples
#define AI_VERSION_PACKED 2       // packed samples
#define AI_LIB_MAX 64

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t ver;
    uint16_t hdr_size;      // 64
    uint16_t fs;            // 360
    uint16_t record;        // MIT-BIH record number, 0 = synthetic
    uint32_t n_samples;     // samples that follow the header
    uint32_t n_marks;       // ai_mark_t entries after the samples
    float    codes_per_mv;
    uint16_t zero_code;     // code for 0 mV
    uint16_t reserved;
    uint32_t payload_crc32; // zlib CRC-32 of everything after the header
    uint32_t created_unix;
    uint32_t packed_bytes;  // version 2: bytes of packed samples (0 in version 1)
    uint8_t  pad[24];
} ai_header_t;

typedef struct __attribute__((packed)) {
    uint32_t sample;        // annotated beat position (sample index)
    uint8_t  label;         // AAMI 0..4
    uint8_t  pad[3];
} ai_mark_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;         // AI_LIB_MAGIC
    uint16_t ver;           // 1
    uint16_t hdr_size;      // 64
    uint16_t n_records;
    uint16_t entry_size;    // 16
    uint32_t table_crc32;   // CRC-32 of the entry table
    uint32_t created_unix;
    uint8_t  pad[44];
} ai_lib_header_t;

typedef struct __attribute__((packed)) {
    uint32_t offset;        // from the start of the library
    uint32_t size;          // bytes of this record's image
    uint16_t record;        // MIT-BIH record number (copy of its header's)
    uint16_t reserved;
    uint32_t reserved2;
} ai_lib_entry_t;

_Static_assert(sizeof(ai_header_t) == 64, "ai_header_t must be 64 bytes");
_Static_assert(sizeof(ai_mark_t) == 8, "ai_mark_t must be 8 bytes");
_Static_assert(sizeof(ai_lib_header_t) == 64, "ai_lib_header_t must be 64 bytes");
_Static_assert(sizeof(ai_lib_entry_t) == 16, "ai_lib_entry_t must be 16 bytes");

typedef struct {
    const ai_header_t *hdr;
    const uint16_t *samples;  // version 1 only (NULL for packed images: read with ai_reader_t)
    const uint8_t *packed;    // version 2 only
    uint32_t packed_bytes;
    const ai_mark_t *marks;
    size_t total_bytes;
} ai_image_t;

// Sequential sample reader for either version.
typedef struct {
    const ai_image_t *img;
    const uint8_t *p;
    uint32_t pos;
    uint16_t prev;
} ai_reader_t;

uint32_t ai_crc32(const void *data, size_t len);

// One record image at base. check = true: CRC and (version 2) a full decode check, about 10-30 ms
// for a 30-minute record on the C5; false: header checks only (use after checking once at boot).
int ai_open_ex(const void *base, size_t size, ai_image_t *img, bool check, char *err, size_t errlen);
int ai_open(const void *base, size_t size, ai_image_t *img, char *err, size_t errlen);  // check = true

// Library or single image: number of records (1 for a single image), 0 if neither.
int ai_lib_count(const void *base, size_t size);
// MIT-BIH record number of entry index (0 if out of range).
uint16_t ai_lib_record(const void *base, size_t size, int index);
// Open entry index (a single image has only index 0).
int ai_lib_open(const void *base, size_t size, int index, ai_image_t *img, bool check, char *err, size_t errlen);

void ai_reader_reset(ai_reader_t *r, const ai_image_t *img);
uint16_t ai_reader_next(ai_reader_t *r);  // the next sample; call at most n_samples times per reset
