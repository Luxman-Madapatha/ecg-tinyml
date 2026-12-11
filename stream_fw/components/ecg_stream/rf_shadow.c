#include "rf_shadow.h"
#include "rf_model.h"

bool rf_available(void) { return RF_N_TREES > 0; }
int rf_trees(void) { return RF_N_TREES; }

void rf_features(const int8_t *x, const float *rr, float f[RF_FEATURES])
{
    for (int i = 0; i < 4; i++) f[i] = rr[i];
    for (int k = 0; k < RF_FEATURES - 4; k++) f[4 + k] = (float)((int)x[6 * k] + 128) / 255.0f;
}

int rf_predict(const float f[RF_FEATURES], float *conf)
{
#if RF_N_TREES > 0
    uint32_t sum[RF_N_CLASSES] = {0};
    for (int t = 0; t < RF_N_TREES; t++) {
        uint32_t base = rf_root[t], i = 0;
        while (rf_feat[base + i] >= 0) i = f[rf_feat[base + i]] <= rf_thr[base + i] ? rf_left[base + i] : rf_right[base + i];
        const uint16_t *p = rf_leaf[rf_left[base + i]];
        for (int c = 0; c < RF_N_CLASSES; c++) sum[c] += p[c];
    }
    int best = 0;
    for (int c = 1; c < RF_N_CLASSES; c++)
        if (sum[c] > sum[best]) best = c;
    if (conf) *conf = (float)sum[best] / (65535.0f * RF_N_TREES);
    return best;
#else
    (void)f;
    if (conf) *conf = 0;
    return -1;
#endif
}
