// PC test of beat_image.c: open beats.bin exactly as the node does, build every packet, and write
// simulated node/hub logs so tools/mode_b_check.py can be exercised without hardware.
//   gcc -std=c11 -O2 -I../components/ecg_common -I../../generator host_test.c ../components/ecg_common/beat_image.c -o host_test
//   ./host_test beats.bin packets.bin node_log.txt hub_log.txt [preset]
#include <stdio.h>
#include <stdlib.h>
#include "beat_image.h"

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s beats.bin packets.bin node_log hub_log [preset]\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    // pad to the partition size, like the real flash (erased flash reads 0xFF)
    size_t part = 0x200000;
    unsigned char *buf = malloc(part);
    for (size_t i = 0; i < part; i++) buf[i] = 0xFF;
    if (fread(buf, 1, size, f) != (size_t)size) return 1;
    fclose(f);

    bi_image_t img;
    char err[128];
    if (bi_open(buf, part, &img, err, sizeof err) != 0) { printf("bi_open failed: %s\n", err); return 1; }
    printf("image ok: %u beats, %u presets, crc 0x%08X\n", (unsigned)img.hdr->n_beats, img.hdr->n_presets,
           (unsigned)img.hdr->payload_crc32);

    FILE *pk = fopen(argv[2], "wb"), *nl = fopen(argv[3], "w"), *hl = fopen(argv[4], "w");
    // every beat of every preset, seq continuing across presets, like pressing the button through all of them
    uint32_t seq = 0;
    int only = argc > 5 ? atoi(argv[5]) : -1;
    for (unsigned p = 0; p < img.hdr->n_presets; p++) {
        if (only >= 0 && (int)p != only) continue;
        printf("preset %u %-10s first %u count %u\n", p, img.presets[p].name,
               (unsigned)img.presets[p].first, (unsigned)img.presets[p].count);
        for (uint32_t pos = 0; pos < img.presets[p].count; pos++, seq++) {
            const bi_beat_t *b = &img.beats[img.presets[p].first + pos];
            ecg_pkt_i8_t pkt;
            bi_make_packet(b, seq, &pkt);
            if (!ecg_pkt_valid(&pkt, sizeof pkt)) { printf("invalid packet at seq %u\n", seq); return 1; }
            fwrite(&pkt, sizeof pkt, 1, pk);
            long long t = 1000000LL + seq * 800000LL;
            fprintf(nl, "0|TX,%u,%u,%u,%u,%u,%c,%u,%lld,12,ok,1900\n", seq, p, pos, b->record, (unsigned)b->beat,
                    "NSVFQ"[b->label], b->rr_ms, t);
            fprintf(nl, "0|ACK,%u,%d,-48\n", seq, 3200 + (int)(seq % 7) * 150);
            fprintf(hl, "0|RX,%u,%u,%u,%c,%u,%lld,-51,%08X,ok\n", pkt.hdr.seq, pkt.hdr.record, (unsigned)pkt.hdr.beat,
                    "NSVFQ"[pkt.hdr.label], pkt.hdr.rr_ms, t + 1700, (unsigned)bi_crc32(pkt.s, ECG_N_SAMPLES));
        }
    }
    fclose(pk); fclose(nl); fclose(hl);
    return 0;
}
