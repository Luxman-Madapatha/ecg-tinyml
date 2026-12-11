#include "analog_image.h"
#include <stdio.h>
#include <string.h>

uint32_t ai_crc32(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    while (len--) {
        crc ^= *p++;
        for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

#define FAIL(...) do { snprintf(err, errlen, __VA_ARGS__); return -1; } while (0)

int ai_open_ex(const void *base, size_t size, ai_image_t *img, bool check, char *err, size_t errlen)
{
    const uint8_t *b = (const uint8_t *)base;
    const ai_header_t *h = (const ai_header_t *)b;
    if (size < sizeof *h) FAIL("image smaller than its header");
    if (h->magic != AI_MAGIC) FAIL("bad magic 0x%08lX (flash ecg_record.bin or ecg_library.bin)", (unsigned long)h->magic);
    if ((h->ver != AI_VERSION && h->ver != AI_VERSION_PACKED) || h->hdr_size != sizeof *h)
        FAIL("image version/header mismatch");
    if (h->fs != 360) FAIL("sample rate %u, player expects 360", h->fs);
    size_t sample_bytes = h->ver == AI_VERSION ? (size_t)h->n_samples * 2 : (size_t)h->packed_bytes;
    size_t total = sizeof *h + sample_bytes + (size_t)h->n_marks * sizeof(ai_mark_t);
    if (total > size) FAIL("image needs %u B, space has %u B", (unsigned)total, (unsigned)size);
    if (check) {
        uint32_t crc = ai_crc32(b + sizeof *h, total - sizeof *h);
        if (crc != h->payload_crc32) FAIL("CRC 0x%08lX != 0x%08lX", (unsigned long)crc, (unsigned long)h->payload_crc32);
    }
    memset(img, 0, sizeof *img);
    img->hdr = h;
    if (h->ver == AI_VERSION) {
        img->samples = (const uint16_t *)(b + sizeof *h);
    } else {
        img->packed = b + sizeof *h;
        img->packed_bytes = h->packed_bytes;
    }
    img->marks = (const ai_mark_t *)(b + sizeof *h + sample_bytes);
    img->total_bytes = total;
    if (check && h->ver == AI_VERSION_PACKED) {  // the packed stream must hold exactly n_samples
        const uint8_t *p = img->packed, *end = p + img->packed_bytes;
        for (uint32_t i = 0; i < h->n_samples; i++) {
            if (p >= end) FAIL("packed samples end early at %lu", (unsigned long)i);
            p += (*p == 0x80) ? 3 : 1;
        }
        if (p != end) FAIL("packed samples: %ld bytes left over", (long)(end - p));
    }
    return 0;
}

int ai_open(const void *base, size_t size, ai_image_t *img, char *err, size_t errlen)
{
    return ai_open_ex(base, size, img, true, err, errlen);
}

static const ai_lib_header_t *lib_header(const void *base, size_t size)
{
    const ai_lib_header_t *L = (const ai_lib_header_t *)base;
    if (size < sizeof *L || L->magic != AI_LIB_MAGIC || L->hdr_size != sizeof *L ||
        L->entry_size != sizeof(ai_lib_entry_t) || L->n_records == 0 || L->n_records > AI_LIB_MAX)
        return NULL;
    if (sizeof *L + (size_t)L->n_records * sizeof(ai_lib_entry_t) > size) return NULL;
    const ai_lib_entry_t *e = (const ai_lib_entry_t *)(L + 1);
    if (ai_crc32(e, (size_t)L->n_records * sizeof *e) != L->table_crc32) return NULL;
    return L;
}

int ai_lib_count(const void *base, size_t size)
{
    const ai_lib_header_t *L = lib_header(base, size);
    if (L) return L->n_records;
    const ai_header_t *h = (const ai_header_t *)base;
    return size >= sizeof *h && h->magic == AI_MAGIC ? 1 : 0;
}

uint16_t ai_lib_record(const void *base, size_t size, int index)
{
    const ai_lib_header_t *L = lib_header(base, size);
    if (L) {
        if (index < 0 || index >= L->n_records) return 0;
        return ((const ai_lib_entry_t *)(L + 1))[index].record;
    }
    const ai_header_t *h = (const ai_header_t *)base;
    return index == 0 && size >= sizeof *h && h->magic == AI_MAGIC ? h->record : 0;
}

int ai_lib_open(const void *base, size_t size, int index, ai_image_t *img, bool check, char *err, size_t errlen)
{
    const ai_lib_header_t *L = lib_header(base, size);
    if (!L) {
        if (index != 0) FAIL("not a library: only record index 0");
        return ai_open_ex(base, size, img, check, err, errlen);
    }
    if (index < 0 || index >= L->n_records) FAIL("record index %d of %u", index, L->n_records);
    const ai_lib_entry_t *e = (const ai_lib_entry_t *)(L + 1) + index;
    if ((size_t)e->offset + e->size > size) FAIL("entry %d beyond the partition", index);
    return ai_open_ex((const uint8_t *)base + e->offset, e->size, img, check, err, errlen);
}

#undef FAIL

void ai_reader_reset(ai_reader_t *r, const ai_image_t *img)
{
    r->img = img;
    r->p = img->packed;
    r->pos = 0;
    r->prev = img->hdr->zero_code;
}

uint16_t ai_reader_next(ai_reader_t *r)
{
    uint16_t v;
    if (r->img->samples) {
        v = r->img->samples[r->pos];
    } else if (*r->p == 0x80) {
        v = (uint16_t)(r->p[1] | (r->p[2] << 8));
        r->p += 3;
    } else {
        v = (uint16_t)(r->prev + (int8_t)*r->p);
        r->p += 1;
    }
    r->prev = v;
    r->pos++;
    return v;
}
