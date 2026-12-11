// Causal 0.5-40 Hz band-pass for 360 Hz ECG: 4th-order Butterworth as two biquads
// (scipy.signal.butter(2, [0.5, 40], "band", fs=360, output="sos")). Live use only needs past samples,
// unlike the zero-phase filtfilt used to make the training beats (see the guide: training/live mismatch).
#pragma once

typedef struct { float z[2][2]; } ef_state_t;

void ef_reset(ef_state_t *s);
float ef_process(ef_state_t *s, float x);
