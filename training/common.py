"""Shared settings, data loading, RR features, models, augmentation and metrics for the training scripts.

Every script imports this file, so the splits, the class order and the input layout live in one place.
Settings can be overridden in config.json next to this file (see config.json for the keys).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "generator"))

DATA = os.path.join(HERE, "data")
MODELS = os.path.join(HERE, "models")
RESULTS = os.path.join(HERE, "results")
for _d in (DATA, MODELS, RESULTS):
    os.makedirs(_d, exist_ok=True)

N_SAMPLES, N_RR, N_CLASSES = 187, 4, 5
LABELS = "NSVFQ"
SCORED = [0, 1, 2, 3]                     # macro-F1 over N, S, V, F (Q has ~15 beats: listed, not scored)
PACED = [102, 104, 107, 217]
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209,
       215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228,
       231, 232, 233, 234]

DEFAULTS = {
    "val_records": [118, 201, 205, 207, 223],   # held out of DS1 by patient: early stopping + the sweep
    "epochs": 60, "batch": 256, "lr": 1e-3, "patience": 10,
    "class_weight_cap": 30.0, "class_weight_power": 1.0, "class_weight_override": {},
    "dropout": 0.25, "lr_patience": 4, "early_stop_classes": "NSV", "min_epochs": 10,
    "aug": {"p_shift": 0.5, "max_shift": 3, "p_noise": 0.5, "snr_db": [12, 30],
            "p_wander": 0.3, "wander_hz": [0.1, 0.5], "p_causal": 0.3},
    "seeds": [0, 1, 2],
}


def config() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    path = os.path.join(HERE, "config.json")
    if os.path.exists(path):
        user = json.load(open(path))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


# ----------------------------------------------------------------------------- data

def rr_features(record, beat_idx, rr_prev_ms, rr_next_ms) -> np.ndarray:
    """Four RR features per beat, as the hub can compute them live (causal local mean):
    pre-RR [s], post-RR [s], pre / local, post / local, where local = mean of the previous 10 pre-RR.
    The two ratios are what carries across patients: an early beat is early relative to that patient."""
    out = np.zeros((len(record), N_RR), np.float32)
    for r in np.unique(record):
        idx = np.where(record == r)[0]
        idx = idx[np.argsort(beat_idx[idx])]
        pre = rr_prev_ms[idx].astype(np.float64) / 1000.0
        post = rr_next_ms[idx].astype(np.float64) / 1000.0
        med = np.median(pre[pre > 0]) if np.any(pre > 0) else 0.8
        pre = np.where(pre > 0, pre, med)
        post = np.where(post > 0, post, med)
        local = np.empty_like(pre)
        for j in range(len(pre)):
            w = pre[max(0, j - 10):j]
            local[j] = w.mean() if len(w) else pre[j]
        local = np.maximum(local, 1e-3)
        out[idx] = np.stack([pre, post, pre / local, post / local], 1)
    return out


def load_dataset(path=None) -> dict:
    """dataset.npz written by 02_split.py: X, Xc (causal-filtered), n_valid, rr, y, record, split."""
    z = np.load(path or os.path.join(DATA, "dataset.npz"))
    return {k: z[k] for k in z.files}


def subset(d: dict, name: str) -> dict:
    m = d["split"] == {"train": 0, "val": 1, "ds2": 2}[name]
    return {k: (v[m] if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == len(m) else v) for k, v in d.items()}


def window_of(d) -> str:
    w = d.get("window")
    return str(w) if w is not None else "kaggle"


def class_weights(y, cap, power=1.0, override=None) -> np.ndarray:
    """Balanced weights (rare classes count as much as N), raised to `power`: 1 = fully balanced,
    0.5 = square root (gentler: fewer false alarms on F and S), 0 = no weighting."""
    n = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    w = np.minimum((len(y) / (N_CLASSES * np.maximum(n, 1))) ** power, cap)
    for c, v in (override or {}).items():         # e.g. {"Q": 1.0, "F": 5.0}: fixed weights for the rarest classes
        w[LABELS.index(c)] = float(v)
    return w


# ----------------------------------------------------------------------------- augmentation (stage 7)

def augment_batch(x, xc, n_valid, rng, aug) -> np.ndarray:
    """Copies of the differences between clean training beats and what the S3 receives.
    x, xc: (b, 187) offline (zero-phase) and causal-filtered versions of the same beats."""
    b = len(x)
    out = np.where((rng.random(b) < aug["p_causal"])[:, None], xc, x).astype(np.float32).copy()
    t = np.arange(N_SAMPLES) / 125.0
    for i in range(b):
        n = int(n_valid[i])
        v = out[i, :n].astype(np.float64)
        if rng.random() < aug["p_wander"]:
            f = rng.uniform(*aug["wander_hz"])
            v = v + rng.uniform(0.05, 0.3) * np.sin(2 * np.pi * f * t[:n] + rng.uniform(0, 2 * np.pi))
        if rng.random() < aug["p_noise"]:
            snr = rng.uniform(*aug["snr_db"])
            v = v + rng.standard_normal(n) * np.sqrt(np.var(v) / 10 ** (snr / 10))
        if rng.random() < aug["p_shift"]:
            s = int(rng.integers(-aug["max_shift"], aug["max_shift"] + 1))
            v = np.roll(v, s)
            if s > 0:
                v[:s] = v[s]
            elif s < 0:
                v[s:] = v[s - 1]
        lo, hi = v.min(), v.max()
        out[i, :n] = (v - lo) / (hi - lo + 1e-9)
        out[i, n:] = 0.0
    return out


def make_sequence(tf, d, batch, aug, seed, weights, use_rr=True):
    """Keras data source for training: augments every batch, yields (inputs, y, sample_weight)."""
    base = getattr(tf.keras.utils, "PyDataset", None) or tf.keras.utils.Sequence

    class BeatSeq(base):
        def __init__(self):
            super().__init__()
            self.rng = np.random.default_rng(seed)
            self.order = self.rng.permutation(len(d["y"]))

        def __len__(self):
            return int(np.ceil(len(self.order) / batch))

        def __getitem__(self, i):
            j = self.order[i * batch:(i + 1) * batch]
            x = augment_batch(d["X"][j], d["Xc"][j], d["n_valid"][j], self.rng, aug)
            rr = d["rr"][j] if use_rr else np.zeros((len(j), N_RR), np.float32)
            y = d["y"][j].astype(np.int32)
            return {"beat": x[..., None], "rr": rr}, y, weights[y].astype(np.float32)

        def on_epoch_end(self):
            self.order = self.rng.permutation(len(d["y"]))

    return BeatSeq()


def inputs(d, use_rr=True) -> dict:
    rr = d["rr"] if use_rr else np.zeros_like(d["rr"])
    return {"beat": d["X"][..., None].astype(np.float32), "rr": rr.astype(np.float32)}


# ----------------------------------------------------------------------------- models (stage 8)

def rr_stats(rr) -> tuple:
    """Mean and variance of the training RR features: fixed inside the model, so the S3 feeds raw values."""
    return rr.mean(0).astype(np.float32), np.maximum(rr.var(0), 1e-6).astype(np.float32)


def rr_branch(tf, rr, stats):
    """Scale the RR features to mean 0 / spread 1 (fixed constants), then 8 ReLU units, so the model
    can combine them (short pre-RR AND long post-RR) instead of ignoring them next to the conv features."""
    L = tf.keras.layers
    mean, var = stats if stats is not None else (np.zeros(N_RR, np.float32), np.ones(N_RR, np.float32))
    h = L.Normalization(mean=mean, variance=var, name="rr_scale")(rr)
    return L.Dense(8, activation="relu", name="rr_dense")(h)


def head(tf, h, dropout):
    """Dropout (training only; TFLite drops it) then the 5-class softmax."""
    L = tf.keras.layers
    if dropout:
        h = L.Dropout(dropout)(h)
    return L.Dense(N_CLASSES, activation="softmax")(h)


def cnn(tf, base=8, layers=3, kernel=5, separable=False, name=None, stats=None, dropout=0.0):
    """The sweep family: `layers` conv layers, filters base, 2*base, 4*base..., max-pool between,
    global average pooling, RR features joined before the softmax. base=8, layers=3 = small_cnn."""
    L = tf.keras.layers
    beat, rr = L.Input((N_SAMPLES, 1), name="beat"), L.Input((N_RR,), name="rr")
    h = beat
    for i in range(layers):
        f = base * 2 ** i
        if separable and i > 0:
            h = L.SeparableConv1D(f, kernel, padding="same", activation="relu")(h)
        else:
            h = L.Conv1D(f, kernel, padding="same", activation="relu")(h)
        if i < layers - 1:
            h = L.MaxPooling1D(2)(h)
    h = L.GlobalAveragePooling1D()(h)
    h = L.Concatenate()([h, rr_branch(tf, rr, stats)])
    out = head(tf, h, dropout)
    return tf.keras.Model([beat, rr], out, name=name or f"cnn_b{base}_l{layers}_k{kernel}{'_sep' if separable else ''}")


def ds_cnn(tf, width=32, blocks=4, stats=None, dropout=0.0):
    L = tf.keras.layers
    beat, rr = L.Input((N_SAMPLES, 1), name="beat"), L.Input((N_RR,), name="rr")
    h = L.Conv1D(width, 5, padding="same", activation="relu")(beat)
    for _ in range(blocks):
        h = L.SeparableConv1D(width, 5, padding="same", activation="relu")(h)
        h = L.MaxPooling1D(2)(h)
    h = L.GlobalAveragePooling1D()(h)
    h = L.Concatenate()([h, rr_branch(tf, rr, stats)])
    out = head(tf, h, dropout)
    return tf.keras.Model([beat, rr], out, name="ds_cnn")


def resnet_kachuee(tf, stats=None, dropout=0.0):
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
    h = L.Concatenate()([h, rr_branch(tf, rr, stats)])
    h = L.Dense(32, activation="relu")(h)
    h = L.Dense(32, activation="relu")(h)
    out = head(tf, h, dropout)
    return tf.keras.Model([beat, rr], out, name="resnet_kachuee")


def build(tf, spec: dict, stats=None, dropout=0.0):
    kind = spec.get("model", "cnn")
    kw = {k: v for k, v in spec.items() if k not in ("model", "use_rr", "seed", "tag")}
    if kind in ("cnn", "small_cnn"):
        return cnn(tf, stats=stats, dropout=dropout, **kw)
    if kind == "ds_cnn":
        return ds_cnn(tf, stats=stats, dropout=dropout, **kw)
    if kind == "resnet":
        return resnet_kachuee(tf, stats=stats, dropout=dropout)
    raise SystemExit(f"unknown model {kind!r} (cnn, small_cnn, ds_cnn, resnet)")


def macs(model) -> int:
    total = 0
    for layer in model.layers:
        name = type(layer).__name__
        try:
            out, inp = layer.output.shape, layer.input.shape
        except Exception:
            continue
        if name == "Conv1D":
            total += out[1] * out[2] * layer.kernel_size[0] * inp[2]
        elif name == "SeparableConv1D":
            total += out[1] * inp[2] * layer.kernel_size[0] + out[1] * inp[2] * out[2]
        elif name == "Dense":
            total += layer.units * layer.kernel.shape[0]
    return int(total)


# ----------------------------------------------------------------------------- metrics (stage 10)

def confusion(y, p) -> np.ndarray:
    cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    np.add.at(cm, (np.asarray(y, int), np.asarray(p, int)), 1)
    return cm


def scores(y, p) -> dict:
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    se = tp / np.maximum(cm.sum(1), 1)
    pp = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * se * pp / np.maximum(se + pp, 1e-12)
    res = {"macro_f1": float(np.mean(f1[SCORED])), "nsv_f1": float(np.mean(f1[:3])), "accuracy": float(tp.sum() / max(cm.sum(), 1)),
           "n": int(cm.sum()), "confusion": cm.tolist()}
    for c in range(N_CLASSES):
        res[f"se_{LABELS[c]}"], res[f"pp_{LABELS[c]}"], res[f"f1_{LABELS[c]}"] = float(se[c]), float(pp[c]), float(f1[c])
    return res


def print_scores(title, s):
    print(f"\n{title}: macro-F1 (N,S,V,F) = {s['macro_f1']:.3f}   mean F1 (N,S,V) = {s['nsv_f1']:.3f}   accuracy = {s['accuracy']:.3f}   beats = {s['n']}")
    print("class    Se      +P      F1")
    for c in LABELS:
        print(f"  {c}   {s['se_' + c]:.3f}   {s['pp_' + c]:.3f}   {s['f1_' + c]:.3f}")
    print("confusion (rows = true N S V F Q, columns = predicted):")
    for c, row in zip(LABELS, s["confusion"]):
        print(f"  {c} " + " ".join(f"{v:7d}" for v in row))


def append_csv(path, row: dict):
    """Append a row; if the columns changed since the file was started, rewrite it with all columns."""
    rows, fields = [], list(row)
    if os.path.exists(path):
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            old = list(r.fieldnames or [])
            rows = [{k: v for k, v in x.items() if k is not None} for x in r]
        if old == fields:
            with open(path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            return
        fields = old + [k for k in fields if k not in old]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows + [row])


def macro_f1_callback(tf, val_inputs, val_y):
    class MacroF1(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p = self.model.predict(val_inputs, batch_size=1024, verbose=0).argmax(1)
            s = scores(val_y, p)
            if logs is not None:
                logs["val_macro_f1"] = s["macro_f1"]
                logs["val_nsv_f1"] = s["nsv_f1"]
            print(f"  epoch {epoch + 1}: val macro-F1 {s['macro_f1']:.3f}  N,S,V {s['nsv_f1']:.3f}  "
                  f"Se S {s['se_S']:.2f}  Se V {s['se_V']:.2f}")
    return MacroF1()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")
