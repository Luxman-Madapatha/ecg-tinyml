// Shadow classifier: a random forest that classifies every beat next to the CNN, as an independent
// second opinion of a different model type (trees on simple features, not convolutions). It never
// raises alarms itself: the hub logs both answers (K lines) and counts how often they agree.
//
// Features (same as training/03_baseline.py): the 4 RR features given to the CNN, then every 6th
// sample of the 187-sample beat (32 samples), as values 0..1. The trees live in rf_model.h, written by
// training/17_rf_shadow.py (a placeholder with no trees means: no shadow model).
// Plain C, shared by the hub and the PC host test.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define RF_FEATURES 36

bool rf_available(void);
int rf_trees(void);
// Features for one beat: x = the 187 int8 beat samples (q = 255 v - 128), rr = the 4 RR features.
void rf_features(const int8_t *x, const float *rr, float f[RF_FEATURES]);
// Class 0..4 (N S V F Q) with *conf = its share of the forest's vote, or -1 when there is no model.
int rf_predict(const float f[RF_FEATURES], float *conf);
