// Beat classifier hook. stream_proc calls whichever classifier is registered; with none, beats are
// still detected and cut but not classified (C lines show '-').
// The TinyML model (Part 1) registers itself from hub/optional/tflm_classifier (idf.py -DWITH_TFLM=1).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {  // the TFLM classifier is C++; these functions are C
#endif

#define CLS_N_RR 4  // pre-RR [s], post-RR [s], pre / local, post / local (local = mean of the previous 10 pre-RR)

typedef struct {
    const char *name;
    int (*init)(void);  // 0 = ready
    // x: 187 int8 samples in the Mode A/B packet scale (q = round(255 * v) - 128, v in 0..1).
    // rr: the CLS_N_RR features above, as computed by stream_proc (same as training/common.py rr_features).
    // Returns the class 0..4 (N S V F Q), or -1 on error; *conf = its probability 0..1.
    int (*run)(const int8_t *x, const float *rr, float *conf);
    // Optional (may be NULL): run the built-in golden vectors, print EVT,golden,... and return the failures.
    int (*selftest)(void);
    // Optional (may be NULL): one status line (timing etc.) into buf, without newline; returns its length.
    int (*report)(char *buf, size_t len);
} classifier_t;

void classifier_register(const classifier_t *c);
const classifier_t *classifier_get(void);  // NULL if none registered or init failed
int classifier_start(void);                 // calls init(); 0 = ready, -1 = none / failed

#ifdef __cplusplus
}
#endif
