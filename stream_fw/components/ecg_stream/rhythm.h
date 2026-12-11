// Rhythm monitor: turns the stream of classified beats into what a user needs to know.
//   - heart rate, brady / tachy
//   - irregular rhythm (possible atrial fibrillation) from the RR intervals, with hysteresis
//   - pauses, runs of 3+ V beats, V and S beats per minute
//   - frequent V / frequent S (counts over 60 s): the pattern alarms that replace single-beat alarms
// Plain C, called by stream_proc after each classified beat; shared with the PC host test.
//
// Why: the beat model learned "early beat = S". In atrial fibrillation every beat comes at a random time,
// so N beats are called S over and over. Flagging the rhythm as irregular turns those false S beats into
// one correct "irregular rhythm" alert (the main false-alarm source on DS2: records 202, 210, 219, 221, 222).
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define RH_WIN 16  // RR intervals in the irregularity window

typedef struct {
    // irregularity: computed over the last RH_WIN RR intervals that do not touch a V beat
    // (defaults chosen on DS1 with training/12_rhythm_check.py --tune)
    float af_nrmssd;    // enter-AF threshold on RMSSD / mean RR            (default 0.15)
    float af_pdiff;     // and on the share of |dRR| > 10 % of mean RR     (default 0.60)
    int af_enter;       // beats in a row above both thresholds to enter   (default 20)
    int af_exit;        // beats in a row below to leave                    (default 32)
    // learned irregular-rhythm model (rhythm_ml_model.h, written by training/18_rhythm_ml.py): replaces the two
    // thresholds above by a logistic regression on 7 features of the same RR window plus the share of S calls;
    // the hysteresis (af_enter / af_exit) stays. Off unless a model is built in and af_ml is set (hub key y).
    bool af_ml;
    float af_ml_z;      // enter-AF threshold on the model's logit (log(p / (1 - p)))
    float brady_bpm;    // default 50
    float tachy_bpm;    // default 120
    int rate_beats;     // beats in a row beyond a rate limit to report it (default 8)
    float pause_s;      // RR longer than this is a pause                  (default 2.0)
    int vrun;           // this many V in a row is a run                   (default 3)
    bool vrun_all;      // count every V call in a run, also those below the confidence floor: a weak
                        // middle beat of a real triplet otherwise breaks the run (default false: on DS1 it caught
                        // 1 more of 43 runs for more false runs, so confident calls only were kept)
    // ectopy burden: alarms on patterns, not on single beats (feature 3). Counted over the last 60 s of
    // stream, only confident calls (not below the confidence floor); S is not counted while the rhythm
    // is flagged irregular (AF explains it).
    int v_per_min;      // frequent V: start at this many V in 60 s          (default 12, chosen on DS1)
    int s_per_min;      // frequent S: start at this many S in 60 s          (default 20, chosen on DS1)
} rh_config_t;

enum { RH_AF = 1, RH_BRADY = 2, RH_TACHY = 4, RH_VFREQ = 8, RH_SFREQ = 16 };  // state bits

// What happened at this beat (several can happen at once: up to RH_MAX_EV)
enum { RH_EV_NONE = 0, RH_EV_AF_START, RH_EV_AF_END, RH_EV_BRADY_START, RH_EV_BRADY_END, RH_EV_TACHY_START,
       RH_EV_TACHY_END, RH_EV_PAUSE, RH_EV_VRUN, RH_EV_VFREQ_START, RH_EV_VFREQ_END, RH_EV_SFREQ_START,
       RH_EV_SFREQ_END, RH_EV_SQ_START, RH_EV_SQ_END, RH_EV_PATIENT };
// SQ_*: signal quality (sqi.h), raised by stream_proc; PATIENT: the node switched to another record (value = record)
#define RH_MAX_EV 4  // events one beat can raise
#define RH_RING 128  // V / S beat times kept for the 60 s counts

typedef struct {
    rh_config_t cfg;
    float rr[RH_WIN];   // valid RR intervals (s), ring
    int rr_n;           // number stored, total (ring index = rr_n % RH_WIN)
    float last_rr;      // previous valid RR, for dRR
    bool last_valid;
    int prev_cls;       // class of the previous beat (-1 unclassified, -2 none since reset)
    int above, below;   // AF hysteresis counters
    int slow, fast, rate_ok;
    int v_streak;
    uint8_t state;
    float hr_bpm;       // mean of the last 8 RR
    float hr_rr[8];
    int hr_n;
    float nrmssd, pdiff;
    float ml_f[8];      // learned model: its features at the last valid beat, and its logit
    float ml_z;
    bool ml_valid;      // ml_z belongs to the current window (enough RR intervals)
    bool rule_irr;      // the hand-tuned rule's per-beat decision (both are computed; af_ml chooses)
    int8_t cls_ring[RH_WIN];  // classes of the last RH_WIN beats (-1 = none / bad signal), for the share of S
    int cls_n;
    uint32_t minute, v_cur, s_cur, v_last, s_last;  // per-minute counts (minute of stream time)
    uint32_t s_in_af;   // S calls made while the rhythm was flagged irregular (explained by AF)
    uint32_t sq_beats, sq_pauses;  // beats left out for bad signal, long RR not reported (bad signal)
    uint32_t beats;
    uint32_t vt[RH_RING], st[RH_RING];  // stream index of recent confident V / S calls, rings
    uint32_t vt_n, st_n;
    int v_60, s_60;     // V / S in the last 60 s
} rh_state_t;

void rh_default_config(rh_config_t *c);
void rh_init(rh_state_t *r, const rh_config_t *c);  // c may be NULL: defaults
void rh_reset(rh_state_t *r);                       // after a detector reset: forget the RR history
// Signal quality of a beat (feature 4, sqi.h): RH_SQ_BEAT = the beat lies in bad signal (it does not count:
// no V / S count, breaks a V run, its RR intervals stay out of the irregularity window and the heart rate);
// RH_SQ_GAP = bad signal since the previous beat (a long RR is not reported as a pause).
enum { RH_SQ_BEAT = 1, RH_SQ_GAP = 2 };

// One classified beat: n = stream sample index (360 Hz), rr_s = its pre-RR, cls = 0..4 (N S V F Q) or -1,
// unsure = the call is below the confidence floor, sq = RH_SQ_* bits. Writes up to RH_MAX_EV RH_EV_* events into ev[] with
// their values (pause s, run length, irregularity, bpm, count in 60 s) and returns how many.
int rh_beat(rh_state_t *r, uint32_t n, float rr_s, int cls, bool unsure, uint8_t sq, int ev[RH_MAX_EV],
            float val[RH_MAX_EV]);
const char *rh_event_name(int ev);
// State as letters for the H line: "-" normal, else any of A (irregular / possible AF), B (brady), T (tachy),
// V (frequent V), S (frequent S)
void rh_state_str(uint8_t state, char out[8]);
bool rh_ml_available(void);  // a learned irregular-rhythm model is built in
// Irregular rhythm by the learned model (true, if one is built in) or the hand-tuned rule (false), each with its
// own enter / exit counts. Returns the mode now in use.
bool rh_set_ml(rh_config_t *c, bool on);
