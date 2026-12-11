// TensorFlow Lite Micro classifier for the Mode D hub: runs the Part 1 INT8 model on every cut beat.
// Registers itself with ecg_stream's classifier hook at start-up (see classifier.h).
//
// Model (training/models/model_card.json): two int8 inputs, found here by size, not by position:
//   beat [1,187,1]  scale 1/255, zero point -128   (the same quantisation as the beat packets: copied straight in)
//   rr   [1,4]      raw seconds and ratios          (quantised here with the tensor's own scale / zero point;
//                                                    the model scales them internally with its training stats)
// Output int8 [1,5], classes N S V F Q.
//
// Files next to this one:
//   model_data.cc  the model as a C array   (written by training/08_export.py)
//   golden.h       50 beats + the outputs Python gave for them   (written by 08_export.py; optional)
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "classifier.h"
#include "esp_timer.h"
#include "mbedtls/sha256.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
// The schema header moved in newer esp-tflite-micro (1.4+); the interpreter header usually brings it in anyway
#if __has_include("tensorflow/lite/schema/schema_generated.h")
#include "tensorflow/lite/schema/schema_generated.h"
#elif __has_include("tensorflow/compiler/mlir/lite/schema/schema_generated.h")
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#endif

#if __has_include("golden.h")
#include "golden.h"
#define HAVE_GOLDEN 1
#else
#define HAVE_GOLDEN 0
#endif

#ifndef TFLM_ARENA_KB
#define TFLM_ARENA_KB 48  // the chosen model uses about 10-15 kB; the start-up line prints the real figure
#endif

namespace {
constexpr int kBeat = 187, kRR = CLS_N_RR, kClasses = 5;
alignas(16) uint8_t arena[TFLM_ARENA_KB * 1024];
tflite::MicroInterpreter *interp = nullptr;
TfLiteTensor *in_beat = nullptr, *in_rr = nullptr, *out = nullptr;
int64_t t_sum, t_max;
uint32_t t_n;

int elements(const TfLiteTensor *t)
{
    int n = 1;
    for (int i = 0; i < t->dims->size; i++) n *= t->dims->data[i];
    return n;
}

int8_t quant(float v, const TfLiteTensor *t)
{
    long q = lrintf(v / t->params.scale) + t->params.zero_point;
    return (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
}

// Inputs already in the model's int8 scale (golden vectors), or NULL to keep what is there.
int invoke(const int8_t *beat_q, const int8_t *rr_q)
{
    if (beat_q) memcpy(in_beat->data.int8, beat_q, kBeat);
    if (rr_q) memcpy(in_rr->data.int8, rr_q, kRR);
    int64_t t0 = esp_timer_get_time();
    TfLiteStatus st = interp->Invoke();
    int64_t dt = esp_timer_get_time() - t0;
    t_sum += dt;
    t_n++;
    if (dt > t_max) t_max = dt;
    return st == kTfLiteOk ? 0 : -1;
}

int tflm_init(void)
{
    if (g_model_len < 16) {
        printf("EVT,classifier_error,no model in model_data.cc (run training/08_export.py)\n");
        return -1;
    }
    const tflite::Model *model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("EVT,classifier_error,schema %lu != %d\n", (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
        return -1;
    }
    // The 10 ops of the chosen model (model_card.json "ops"), plus two spares for other Part 1 shapes.
    static tflite::MicroMutableOpResolver<12> ops;
    ops.AddConcatenation();
    ops.AddConv2D();
    ops.AddExpandDims();
    ops.AddFullyConnected();
    ops.AddMaxPool2D();
    ops.AddMean();
    ops.AddMul();
    ops.AddReshape();
    ops.AddSoftmax();
    ops.AddSub();
    ops.AddDepthwiseConv2D();  // ds_cnn
    ops.AddAdd();              // resnet
    static tflite::MicroInterpreter in(model, ops, arena, sizeof arena);
    if (in.AllocateTensors() != kTfLiteOk) {
        printf("EVT,classifier_error,AllocateTensors failed (an op is missing above - the log names it - "
               "or raise TFLM_ARENA_KB)\n");
        return -1;
    }
    for (size_t i = 0; i < in.inputs_size(); i++) {
        TfLiteTensor *t = in.input(i);
        if (elements(t) == kBeat) in_beat = t;
        else if (elements(t) == kRR) in_rr = t;
    }
    out = in.output(0);
    if (!in_beat || !in_rr || elements(out) != kClasses || in_beat->type != kTfLiteInt8 || in_rr->type != kTfLiteInt8 ||
        out->type != kTfLiteInt8) {
        printf("EVT,classifier_error,need int8 inputs [187] and [4] and int8 output [5] (inputs=%u)\n",
               (unsigned)in.inputs_size());
        return -1;
    }
    unsigned char sha[32];
    mbedtls_sha256(g_model, g_model_len, sha, 0);
    printf("EVT,classifier_model,bytes=%u,sha256=%02x%02x%02x%02x%02x%02x%02x%02x,arena_used=%u/%u,"
           "beat_scale=%.6f/%d,rr_scale=%.6f/%d\n",
           g_model_len, sha[0], sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7], (unsigned)in.arena_used_bytes(),
           (unsigned)sizeof arena, (double)in_beat->params.scale, (int)in_beat->params.zero_point,
           (double)in_rr->params.scale, (int)in_rr->params.zero_point);
    if (fabsf(in_beat->params.scale - 1.0f / 255.0f) > 1e-6f || in_beat->params.zero_point != -128)
        printf("EVT,classifier_note,beat input scale differs from the packets: samples are re-quantised\n");
    interp = &in;
    return 0;
}

int tflm_run(const int8_t *q, const float *rr, float *conf)
{
    if (fabsf(in_beat->params.scale - 1.0f / 255.0f) < 1e-6f && in_beat->params.zero_point == -128) {
        memcpy(in_beat->data.int8, q, kBeat);
    } else {
        for (int i = 0; i < kBeat; i++) in_beat->data.int8[i] = quant((q[i] + 128) / 255.0f, in_beat);
    }
    for (int i = 0; i < kRR; i++) in_rr->data.int8[i] = quant(rr[i], in_rr);
    if (invoke(nullptr, nullptr)) return -1;
    float p[kClasses], sum = 0;
    for (int k = 0; k < kClasses; k++) {
        p[k] = (out->data.int8[k] - out->params.zero_point) * out->params.scale;
        sum += p[k];
    }
    int best = 0;
#ifdef GOLDEN_HAS_CLASS_FACTOR  // decision offsets from 06_evaluate.py --calibrate
    for (int k = 1; k < kClasses; k++)
        if (p[k] * class_factor[k] > p[best] * class_factor[best]) best = k;
#else
    for (int k = 1; k < kClasses; k++)
        if (p[k] > p[best]) best = k;
#endif
    *conf = sum > 0 ? p[best] / sum : 0;
    return best;
}

// The contract with Python: the same int8 inputs must give the same int8 outputs (+-1 LSB).
int tflm_selftest(void)
{
#if HAVE_GOLDEN
    int fail = 0, max_diff = 0, agree = 0;
    int64_t s0 = t_sum;
    uint32_t n0 = t_n;
    for (int i = 0; i < GOLDEN_N; i++) {
        if (invoke(golden_beat[i], golden_rr[i])) {
            fail++;
            continue;
        }
        int d = 0, best = 0;
        for (int k = 0; k < kClasses; k++) {
            int e = abs(out->data.int8[k] - golden_out[i][k]);
            if (e > d) d = e;
            if (out->data.int8[k] > out->data.int8[best]) best = k;
        }
        if (d > max_diff) max_diff = d;
        if (d > 1) {
            fail++;
            if (fail <= 3)
                printf("EVT,golden_diff,beat=%d,got=%d %d %d %d %d,want=%d %d %d %d %d\n", i, out->data.int8[0],
                       out->data.int8[1], out->data.int8[2], out->data.int8[3], out->data.int8[4], golden_out[i][0],
                       golden_out[i][1], golden_out[i][2], golden_out[i][3], golden_out[i][4]);
        }
        agree += best == golden_label[i];
    }
    uint32_t n = t_n - n0;
    printf("EVT,golden,pass=%d/%d,max_diff_lsb=%d,true_label=%d/%d,invoke_us=%" PRId64 ",%s\n", GOLDEN_N - fail,
           GOLDEN_N, max_diff, agree, GOLDEN_N, n ? (t_sum - s0) / n : 0, fail ? "FAIL" : "PASS");
    return fail;
#else
    printf("EVT,golden,skipped (no golden.h next to classifier_tflm.cc: copy training/models/golden.h)\n");
    return 0;
#endif
}

int tflm_report(char *buf, size_t len)
{
    return snprintf(buf, len, "CLS,invokes=%" PRIu32 ",avg_us=%" PRId64 ",max_us=%" PRId64 ",arena_used=%u", t_n,
                    t_n ? t_sum / t_n : 0, t_max, interp ? (unsigned)interp->arena_used_bytes() : 0u);
}

const classifier_t kTflm = {"tflm", tflm_init, tflm_run, tflm_selftest, tflm_report};

struct Register {
    Register() { classifier_register(&kTflm); }
} register_at_startup;
}  // namespace
