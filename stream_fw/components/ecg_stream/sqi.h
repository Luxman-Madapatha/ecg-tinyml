// Signal quality (section 3, feature 4): is the ECG good enough to trust the beats and alerts made from it?
// Plain C, called by stream_proc for every sample, detection and cut beat; shared with the PC host test.
//
// Every 1 s block of stream gets checked for:
//   L  lead-off   the node's ES_F_LEADOFF flag, or the raw signal stuck at a rail for half the block
//                 (an AD8232 output saturates when an electrode comes off)
//   F  flat line  raw peak-to-peak below flat_mv for 2 s (amplifier connected, no electrode signal)
//   C  clipping   a few raw samples at a rail (gain too high / big movement)
//   N  noise      high-frequency energy (muscle noise) large next to the QRS amplitude
//   A  artefact   filtered peak-to-peak much larger than the QRS amplitude (electrode motion)
//   B  odd beats  recent beats look like none of the recent beat shapes (templates)
// Any of them marks the block bad; the bad state ends after `hold` good blocks in a row.
// Beats whose window touches a bad block are reported with a '~' flag and do not count for the rhythm
// monitor or the alerts; a pause that spans a bad block is not reported as a pause.
//
// The thresholds of N, A and B are chosen on DS1 + NSTDB noise with training/15_sqi_check.py --tune.
// The measured values behind them are printed on Q lines (key q on the hub, --q in host_stream), so the
// tuner can try thresholds without re-running the C code; the QRS reference and the templates do not
// depend on the thresholds, so the printed values are the same for every setting.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define SQ_BLOCK 360   // samples per decision block (1 s)
#define SQ_HIST 64     // decided blocks kept (64 s), for beat and pause lookups
#define SQ_TMPL 4      // beat shapes kept
#define SQ_TLEN 48     // template length: first 48 samples of a 125 Hz beat = 0.38 s from the R-peak
#define SQ_QRS 8       // recent clean detection amplitudes, median = QRS reference
#define SQ_LAST 4      // beats in the odd-beat check

enum { SQ_LEADOFF = 1, SQ_FLAT = 2, SQ_CLIP = 4, SQ_NOISE = 8, SQ_ARTEFACT = 16, SQ_BEATS = 32 };

typedef struct {
    float flat_mv;    // flat: raw peak-to-peak below this for 2 blocks             (default 0.04 mV)
    int rail;         // a code within this of 0 or 4095 is at a rail               (default 4)
    int leadoff_n;    // lead-off: this many rail samples in a block                (default 180 = half)
    int clip_n;       // clipping: this many rail samples in a block (chosen with 15_sqi_check.py)
    float hf_ratio;   // noise: RMS of the raw second difference / QRS amplitude above this
    float pp_ratio;   // artefact: filtered peak-to-peak / QRS amplitude above this
    float corr_min;   // a beat is odd when its best template correlation is below this
    int bad_beats;    // odd beats among the last SQ_LAST that make the block bad
    int hold;         // good blocks in a row that end a bad stretch               (default 2)
} sq_config_t;

// one decided block (the values printed on the Q line)
typedef struct {
    uint32_t n;            // stream index of the block's first sample
    uint8_t raw;           // SQ_* flags of this block alone
    uint8_t reason;        // SQ_* flags of the whole current bad stretch (0 when good)
    bool bad;              // bad state at this block (includes the hold)
    bool changed;          // bad state started or ended at this block
    float pp_raw, ypp, hf, qrs, hf_r, pp_r;  // mV, mV, mV, mV, ratios (0 while no QRS reference)
    int rail_n;
    float corr[SQ_LAST];   // best template correlation of the last beats, newest first (-1 = none yet)
} sq_block_t;

typedef struct {
    sq_config_t cfg;
    // block being filled
    uint32_t blk;          // block index (stream index / SQ_BLOCK)
    int cnt, rail_n;
    float rmin, rmax, ymin, ymax, x1, x2;
    double d2ss;
    int d2n;
    bool lo_flag, started;
    // last decided block
    sq_block_t last;
    bool have_last;
    uint32_t last_blk;
    // QRS reference
    float amp[SQ_QRS];
    int amp_n;
    float qrs;
    // beat templates
    float tmpl[SQ_TMPL][SQ_TLEN];
    uint8_t tcount[SQ_TMPL];
    bool tvalid[SQ_TMPL];
    uint32_t nbeats;
    float corr[SQ_LAST];   // newest first
    // decisions
    uint32_t hist_blk[SQ_HIST];
    uint8_t hist[SQ_HIST];  // bit 7: bad state, bits 0-5: raw flags
    bool bad;
    uint8_t reason;
    int good_run;
    uint32_t bad_blocks, blocks;
} sq_state_t;

void sq_default_config(sq_config_t *c);
void sq_init(sq_state_t *s, const sq_config_t *c);  // c may be NULL: defaults
void sq_reset(sq_state_t *s);                       // stream jump: drop the block being filled
// One sample: n = stream index, code = raw ADC code, x = raw mV, y = filtered mV, leadoff = node flag.
// Returns true when the previous block was decided (written to *out).
bool sq_sample(sq_state_t *s, uint32_t n, uint16_t code, float x, float y, bool leadoff, sq_block_t *out);
void sq_detection(sq_state_t *s, float amp);              // an R-peak and its amplitude (mV)
float sq_beat(sq_state_t *s, const int8_t *beat, int n_valid);  // a cut beat; returns its best correlation
bool sq_bad_between(const sq_state_t *s, uint32_t a, uint32_t b);  // any bad block overlapping [a, b]
bool sq_decided(const sq_state_t *s, uint32_t n);         // the block holding n is decided
void sq_reason_str(uint8_t reason, char out[8]);          // "-" or letters L F C N A B
