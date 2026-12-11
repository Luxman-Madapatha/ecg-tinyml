#include "beat_image.h"
#include <stdio.h>
#include <string.h>

uint32_t bi_crc32(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    while (len--) {
        crc ^= *p++;
        for (int k = 0; k < 8; k++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

int bi_open(const void *base, size_t size, bi_image_t *img, char *err, size_t errlen)
{
    const uint8_t *b = (const uint8_t *)base;
    const bi_header_t *h = (const bi_header_t *)b;
#define FAIL(...) do { snprintf(err, errlen, __VA_ARGS__); return -1; } while (0)
    if (size < sizeof(bi_header_t)) FAIL("partition smaller than header");
    if (h->magic != BI_MAGIC) FAIL("bad magic 0x%08lX (partition empty? flash beats.bin)", (unsigned long)h->magic);
    if (h->ver != BI_VERSION) FAIL("image version %u, firmware expects %u", h->ver, BI_VERSION);
    if (h->hdr_size != sizeof(bi_header_t)) FAIL("header size %u", h->hdr_size);
    if (h->beat_size != sizeof(bi_beat_t)) FAIL("beat size %u, expected %u", h->beat_size, (unsigned)sizeof(bi_beat_t));
    if (h->fmt != ECG_FMT_INT8) FAIL("fmt %u, only int8 supported", h->fmt);
    if (h->n_presets == 0 || h->n_presets > 64) FAIL("n_presets %u", h->n_presets);
    size_t total = sizeof(bi_header_t) + (size_t)h->n_presets * sizeof(bi_preset_t)
                 + (size_t)h->n_beats * sizeof(bi_beat_t);
    if (total > size) FAIL("image needs %u B, partition has %u B", (unsigned)total, (unsigned)size);
    uint32_t crc = bi_crc32(b + sizeof(bi_header_t), total - sizeof(bi_header_t));
    if (crc != h->payload_crc32) FAIL("CRC 0x%08lX != 0x%08lX (image corrupt or partly flashed)",
                                      (unsigned long)crc, (unsigned long)h->payload_crc32);
    const bi_preset_t *p = (const bi_preset_t *)(b + sizeof(bi_header_t));
    for (unsigned i = 0; i < h->n_presets; i++) {
        if (p[i].count == 0 || p[i].first + p[i].count > h->n_beats) FAIL("preset %u out of range", i);
    }
#undef FAIL
    img->hdr = h;
    img->presets = p;
    img->beats = (const bi_beat_t *)(b + sizeof(bi_header_t) + (size_t)h->n_presets * sizeof(bi_preset_t));
    img->total_bytes = total;
    return 0;
}

void bi_make_packet(const bi_beat_t *b, uint32_t seq, ecg_pkt_i8_t *out)
{
    out->hdr.magic = ECG_MAGIC;
    out->hdr.ver = ECG_VERSION;
    out->hdr.seq = seq;
    out->hdr.record = b->record;
    out->hdr.beat = b->beat;
    out->hdr.label = b->label;
    out->hdr.rr_ms = b->rr_ms;
    out->hdr.fmt = ECG_FMT_INT8;
    memcpy(out->s, b->s, ECG_N_SAMPLES);
}
