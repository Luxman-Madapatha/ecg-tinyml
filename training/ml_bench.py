#!/usr/bin/env python3
"""ml_bench.py: how fast does THIS PC train the project's models? (Do I need a GPU?)

Trains the three model shapes suggested for the project on a data set of the project's size
(about 100 000 beats x 187 samples + 4 RR features, 5 classes, N-heavy like MIT-BIH), times each,
then does the INT8 conversion and times PC inference. From those times it estimates:
  - one full training run (30 epochs)
  - the model sweep in plan step 1.4 (60 small models)
and prints a verdict: CPU is enough, or a GPU would really help.

The data is random by default (speed does not depend on what the numbers are; accuracy here means
nothing). Pass --npz with the Part 2.1 beats to time on the real data instead.

  pip install tensorflow numpy          (CPU build is enough; on Windows this installs the CPU version)
  python ml_bench.py                     (about 5-15 minutes)
  python ml_bench.py --quick             (about 1-3 minutes, rougher numbers)
  python ml_bench.py --npz ..\\generator\\beats.npz

Results are also written to ml_bench_results.csv.
"""
import argparse
import csv
import os
import platform
import sys
import tempfile
import time

import numpy as np

N_SAMPLES, N_RR, N_CLASSES = 187, 4, 5
CLASS_SHARE = [0.83, 0.03, 0.07, 0.01, 0.06]  # roughly MIT-BIH N S V F Q


# ----------------------------------------------------------------------------- data

def make_data(n, npz=None, seed=0):
    rng = np.random.default_rng(seed)
    if npz:
        d = np.load(npz)
        x = d["samples"].astype(np.float32)[:, :N_SAMPLES]
        y = d["label"].astype(np.int64)
        rr = d["rr_prev_ms"].astype(np.float32) if "rr_prev_ms" in d.files else rng.uniform(400, 1200, len(y))
        rr_next = d["rr_next_ms"].astype(np.float32) if "rr_next_ms" in d.files else rr
        local = np.convolve(rr, np.ones(10) / 10, mode="same")
        r = np.stack([rr, rr_next, local, rr / np.maximum(local, 1)], 1).astype(np.float32)
        r[:, :3] /= 1000.0
        if n and n < len(y):
            idx = rng.choice(len(y), n, replace=False)
            x, y, r = x[idx], y[idx], r[idx]
        return x[..., None], r, y
    y = rng.choice(N_CLASSES, n, p=CLASS_SHARE)
    x = rng.random((n, N_SAMPLES, 1), dtype=np.float32)
    r = rng.random((n, N_RR), dtype=np.float32)
    return x, r, y


# ----------------------------------------------------------------------------- models

def small_cnn(tf, f=(8, 16, 32), k=(5, 5, 3)):
    """Plan step 1.3 / model 3: three Conv1D, global pooling, RR features joined before the classifier."""
    L = tf.keras.layers
    beat, rr = L.Input((N_SAMPLES, 1), name="beat"), L.Input((N_RR,), name="rr")
    h = beat
    for i, (fi, ki) in enumerate(zip(f, k)):
        h = L.Conv1D(fi, ki, padding="same", activation="relu")(h)
        if i < len(f) - 1:
            h = L.MaxPooling1D(2)(h)
    h = L.GlobalAveragePooling1D()(h)
    h = L.Concatenate()([h, rr])
    out = L.Dense(N_CLASSES, activation="softmax")(h)
    return tf.keras.Model([beat, rr], out, name="small_cnn")


def ds_cnn(tf, width=32, blocks=4):
    """Model 4: depthwise-separable 1D-CNN (MobileNet-style)."""
    L = tf.keras.layers
    beat, rr = L.Input((N_SAMPLES, 1), name="beat"), L.Input((N_RR,), name="rr")
    h = L.Conv1D(width, 5, padding="same", activation="relu")(beat)
    for _ in range(blocks):
        h = L.SeparableConv1D(width, 5, padding="same", activation="relu")(h)
        h = L.MaxPooling1D(2)(h)
    h = L.GlobalAveragePooling1D()(h)
    h = L.Concatenate()([h, rr])
    out = L.Dense(N_CLASSES, activation="softmax")(h)
    return tf.keras.Model([beat, rr], out, name="ds_cnn")


def resnet_kachuee(tf):
    """Model 5: residual 1D-CNN of Kachuee et al. 2018 (5 blocks, 32 filters, kernel 5), + RR input."""
    L = tf.keras.layers
    beat, rr = L.Input((N_SAMPLES, 1), name="beat"), L.Input((N_RR,), name="rr")
    h = L.Conv1D(32, 5, padding="same")(beat)
    for _ in range(5):
        s = h
        h = L.Conv1D(32, 5, padding="same", activation="relu")(h)
        h = L.Conv1D(32, 5, padding="same")(h)
        h = L.ReLU()(L.Add()([h, s]))
        h = L.MaxPooling1D(5, strides=2)(h)
    h = L.Flatten()(h)
    h = L.Concatenate()([h, rr])
    h = L.Dense(32, activation="relu")(h)
    h = L.Dense(32, activation="relu")(h)
    out = L.Dense(N_CLASSES, activation="softmax")(h)
    return tf.keras.Model([beat, rr], out, name="resnet_kachuee")


def macs(model):
    """Multiply-adds per beat, counted from the layer shapes (Conv1D, SeparableConv1D, Dense)."""
    total = 0
    for layer in model.layers:
        name = type(layer).__name__
        try:
            out = layer.output.shape
            inp = layer.input.shape if not isinstance(layer.input, list) else None
        except Exception:
            continue
        if name == "Conv1D" and inp is not None:
            total += out[1] * out[2] * layer.kernel_size[0] * inp[2]
        elif name == "SeparableConv1D" and inp is not None:
            total += out[1] * inp[2] * layer.kernel_size[0] + out[1] * inp[2] * out[2]
        elif name == "Dense":
            total += layer.units * layer.kernel.shape[0]
    return int(total)


# ----------------------------------------------------------------------------- timing

def time_training(tf, model, x, r, y, epochs, batch):
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    times = []

    class T(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, e, logs=None):
            self.t = time.perf_counter()

        def on_epoch_end(self, e, logs=None):
            times.append(time.perf_counter() - self.t)

    w = {c: 1.0 / max(CLASS_SHARE[c], 1e-3) for c in range(N_CLASSES)}  # class weights, as for real training
    model.fit([x, r], y, batch_size=batch, epochs=epochs, verbose=0, callbacks=[T()], class_weight=w)
    steady = times[1:] if len(times) > 1 else times  # the first epoch includes graph building
    return times[0], float(np.mean(steady))


def time_int8(tf, model, x, r):
    """Full-integer INT8 conversion (as plan step 1.5) and PC inference time per beat."""
    t0 = time.perf_counter()

    def rep():
        for i in range(500):
            yield [x[i:i + 1], r[i:i + 1]]  # same order as the model's inputs: beat, rr

    def configure(conv):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        return conv.convert()

    try:
        blob = configure(tf.lite.TFLiteConverter.from_keras_model(model))
    except Exception:  # newer Keras: go through a SavedModel instead
        d = tempfile.mkdtemp()
        model.export(d) if hasattr(model, "export") else tf.saved_model.save(model, d)
        blob = configure(tf.lite.TFLiteConverter.from_saved_model(d))
    t_conv = time.perf_counter() - t0

    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    for d in it.get_input_details():  # dummy int8 input of the right shape
        it.set_tensor(d["index"], np.zeros(d["shape"], np.int8))
    for _ in range(50):
        it.invoke()
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        it.invoke()
    return t_conv, len(blob), (time.perf_counter() - t0) / n


# ----------------------------------------------------------------------------- main

def fmt_t(s):
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beats", type=int, default=100_000, help="training set size (MIT-BIH has about 100 000 beats)")
    p.add_argument("--epochs", type=int, default=3, help="epochs timed per model (first is warm-up)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--npz", help="time on the Part 2.1 beats instead of random data")
    p.add_argument("--models", default="small,ds,resnet")
    p.add_argument("--full-epochs", type=int, default=30, help="epochs of a real training run, for the estimate")
    p.add_argument("--sweep", type=int, default=60, help="models in the step 1.4 sweep, for the estimate")
    p.add_argument("--quick", action="store_true", help="30 000 beats, 2 epochs")
    p.add_argument("--threads", type=int, default=0, help="0 = TensorFlow's choice")
    a = p.parse_args()
    if a.quick:
        a.beats, a.epochs = 30_000, 2

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    if a.threads:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Python {platform.python_version()}  TensorFlow {tf.__version__}  on {platform.system()} {platform.release()}")
    print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores")
    print(f"GPU visible to TensorFlow: {', '.join(g.name for g in gpus) if gpus else 'none (CPU only)'}")
    print(f"Data: {a.beats:,} beats x {N_SAMPLES} samples + {N_RR} RR features "
          f"({'from ' + a.npz if a.npz else 'random'}), batch {a.batch}, {a.epochs} timed epochs per model\n")

    x, r, y = make_data(a.beats, a.npz)
    builders = {"small": small_cnn, "ds": ds_cnn, "resnet": resnet_kachuee}
    rows = []
    for key in a.models.split(","):
        tf.keras.backend.clear_session()
        m = builders[key](tf)
        mac = macs(m)
        print(f"{m.name}: {m.count_params():,} weights, ~{mac / 1e6:.2f} M multiply-adds per beat ... ", end="", flush=True)
        first, epoch = time_training(tf, m, x, r, y, a.epochs, a.batch)
        try:
            t_conv, size, t_inf = time_int8(tf, m, x, r)
        except Exception as e:  # training times still count
            print(f"(INT8 conversion failed: {type(e).__name__}: {str(e)[:120]}) ", end="")
            t_conv, size, t_inf = float("nan"), 0, float("nan")
        row = {"model": m.name, "weights": m.count_params(), "mmacs_per_beat": round(mac / 1e6, 3),
               "first_epoch_s": round(first, 2), "epoch_s": round(epoch, 2), "beats_per_s": round(len(y) / epoch),
               "full_run_s": round(epoch * a.full_epochs, 1), "int8_convert_s": round(t_conv, 2),
               "int8_kb": round(size / 1024, 1), "pc_int8_us_per_beat": round(t_inf * 1e6, 1)}
        rows.append(row)
        print(f"{epoch:.1f} s/epoch ({row['beats_per_s']:,} beats/s), INT8 {row['int8_kb']} KB")

    print("\n" + "-" * 92)
    print(f"{'model':16}{'weights':>9}{'M MAC':>8}{'s/epoch':>9}{'beats/s':>10}"
          f"{f'{a.full_epochs}-epoch run':>14}{'INT8 KB':>9}{'PC us/beat':>12}")
    for w in rows:
        print(f"{w['model']:16}{w['weights']:>9,}{w['mmacs_per_beat']:>8}{w['epoch_s']:>9}{w['beats_per_s']:>10,}"
              f"{fmt_t(w['full_run_s']):>14}{w['int8_kb']:>9}{w['pc_int8_us_per_beat']:>12}")
    print("-" * 92)

    small = next((w for w in rows if w["model"] == "small_cnn"), rows[0])
    big = max(rows, key=lambda w: w["full_run_s"])
    sweep_s = small["full_run_s"] * a.sweep * 1.5  # sweep models are on average somewhat larger than the smallest
    print(f"\nEstimates for this PC:")
    print(f"  one {a.full_epochs}-epoch training run : {fmt_t(small['full_run_s'])} (small CNN), "
          f"{fmt_t(big['full_run_s'])} (largest: {big['model']})")
    print(f"  step 1.4 sweep, {a.sweep} models   : about {fmt_t(sweep_s)}")
    print(f"  INT8 conversion                 : {fmt_t(max(w['int8_convert_s'] for w in rows))} per model")
    if big["full_run_s"] < 15 * 60 and sweep_s < 8 * 3600:
        verdict = ("CPU is enough. Every run finishes in minutes and the whole sweep fits in a working day or a night.\n"
                   "  A GPU would save little time on models this small.")
    elif big["full_run_s"] < 60 * 60:
        verdict = ("CPU is workable. Runs take tens of minutes: run the sweep overnight, or use a free cloud GPU\n"
                   "  (Google Colab or Kaggle) for it. Buying a GPU is still optional.")
    else:
        verdict = ("A GPU would help: single runs take over an hour on this PC. Try a free cloud GPU first\n"
                   "  (Google Colab or Kaggle) before buying one.")
    print(f"\nVerdict: {verdict}")
    print("\nNote: the PC INT8 time is NOT the ESP32-S3 time (expect roughly 100-1000x slower on the S3);"
          "\nmeasure that on the board with esp_timer_get_time() (plan step 1.6).")

    with open("ml_bench_results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("Saved ml_bench_results.csv")


if __name__ == "__main__":
    sys.exit(main())
