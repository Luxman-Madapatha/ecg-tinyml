// Learned irregular-rhythm model written by training/18_rhythm_ml.py on 2026-12-10 20:31.
// p > 0.9, enter 16, exit 24; trained on DS1 (22 records)
// Features: rmssd_mean, share_d10, share_d25, sd_mean, range_mean, mean_rr, share_S (rhythm.c ml_logit). AF when the logit > AFML_Z (p > 0.9) for AFML_ENTER
// valid beats in a row; ends after AFML_EXIT below.
#pragma once
#define AFML_N 7
#define AFML_DEFAULT_ON 1
#define AFML_Z 2.1972246170043945f
#define AFML_ENTER 16
#define AFML_EXIT 24
static const float afml_mu[AFML_N] = {0.07428408414125443f, 0.1044548749923706f, 0.04156508669257164f, 0.058986857533454895f, 0.22655165195465088f, 0.7851365804672241f, 0.03573349863290787f};
static const float afml_sd[AFML_N] = {0.08618278801441193f, 0.1887993961572647f, 0.10839175432920456f, 0.06463439762592316f, 0.25320079922676086f, 0.16682614386081696f, 0.10178350657224655f};
static const float afml_w[AFML_N] = {-2.037436008453369f, 3.1357622146606445f, 0.3845800757408142f, 0.8705085515975952f, 1.4334405660629272f, -1.499061107635498f, -0.4254419505596161f};
static const float afml_b = -6.351450443267822f;
