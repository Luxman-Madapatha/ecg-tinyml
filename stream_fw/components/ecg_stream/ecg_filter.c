#include "ecg_filter.h"
#include <string.h>

// b0 b1 b2 a0 a1 a2 per section
static const float SOS[2][6] = {
    {7.876235329493e-02f, 1.575247065899e-01f, 7.876235329493e-02f, 1.0f, -1.067092428636e+00f, 3.842342474415e-01f},
    {1.0f, -2.0f, 1.0f, 1.0f, -1.987664221106e+00f, 9.877417210095e-01f},
};

void ef_reset(ef_state_t *s) { memset(s, 0, sizeof *s); }

float ef_process(ef_state_t *s, float x)
{
    for (int k = 0; k < 2; k++) {  // direct form II transposed
        const float *c = SOS[k];
        float y = c[0] * x + s->z[k][0];
        s->z[k][0] = c[1] * x - c[4] * y + s->z[k][1];
        s->z[k][1] = c[2] * x - c[5] * y;
        x = y;
    }
    return x;
}
