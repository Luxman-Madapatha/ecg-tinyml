// Runs the S3 sampler's detector and beat cutter on a file of ADC codes, printing the same
// R and B lines the S3 prints, so tools/mode_c_check.py can score them.
//   gcc -std=c11 -O2 -I../components/ecg_dsp -I../../generator host_test.c ../components/ecg_dsp/pan_tompkins.c ../components/ecg_dsp/beat_seg.c -lm -o host_test
//   ./host_test sim/adc.bin > sim/detector_log.txt
#include <stdio.h>
#include <stdlib.h>
#include "beat_seg.h"
#include "pan_tompkins.h"

static void print_beat(const bs_beat_t *b)
{
    printf("B,%u,%u,%u,%u,", (unsigned)b->pkt.hdr.seq, (unsigned)b->r, b->n_valid, b->pkt.hdr.rr_ms);
    for (int k = 0; k < ECG_N_SAMPLES; k++) printf("%02X", (uint8_t)b->pkt.s[k]);
    printf("\n");
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s adc.bin\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    static pt_state_t pt;
    static bs_state_t bs;
    pt_init(&pt);
    bs_init(&bs);
    uint16_t x;
    pt_beat_t beat;
    bs_beat_t out;
    while (fread(&x, 2, 1, f) == 1) {
        bs_push(&bs, x);
        if (pt_process(&pt, x, &beat)) {
            printf("R,%u,%.1f,%d\n", (unsigned)beat.r, beat.amp, beat.searchback);
            bs_add_r(&bs, beat.r);
        }
        while (bs_pop(&bs, &out)) print_beat(&out);
    }
    fclose(f);
    return 0;
}
