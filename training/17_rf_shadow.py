#!/usr/bin/env python3
"""Multi-model pipeline, part 1: a random forest as the hub's SHADOW model (a second opinion of another type).

The CNN stays the main classifier. The forest classifies every beat too, from simple features (the 4 RR
features and every 6th beat sample, as in 03_baseline.py); the hub logs both answers (K lines) and counts
how often they agree. This script:

  1. trains the forest on the training records (same settings as 03_baseline.py),
  2. writes it as plain C: stream_fw/components/ecg_stream/rf_model.h (no extra library on the hub),
  3. checks that the C code gives exactly the same classes as this script (gcc, on the validation beats),
  4. scores both models on DS2, on the beats the hub itself cuts (host_stream sim logs, X lines):
     each model alone, how often they agree, and how often a CNN alarm (S, V or F) is right when the
     forest agrees with it and when it does not. That last line is the case for a shadow model.

  python 17_rf_shadow.py                  # train, export, check, score DS2 (about 5 min)
  python 17_rf_shadow.py --trees 30 --depth 8      # a smaller forest (less flash), then the same
  python 17_rf_shadow.py --smoke          # synthetic data, no MIT-BIH / TensorFlow: tests the export and the C

Writes results/rf_shadow.json. Rebuild the hub afterwards (idf.py build): the shadow model is on by default
(hub key k turns it off and on; a SHADOW line follows every STAT line).
"""
import argparse
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

import common as C

STREAM = os.path.join(C.ROOT, "stream_fw")
ECG = os.path.join(STREAM, "components", "ecg_stream")
HEADER = os.path.join(ECG, "rf_model.h")
N_FEAT = 36


# ----------------------------------------------------------------------------- features (as rf_shadow.c)
def feats_float(rr, beat01):
    """Training features: RR features + every 6th sample of the 0..1 beat (03_baseline.py)."""
    return np.hstack([rr, beat01[:, ::6]]).astype(np.float32)


def feats_int8(rr, beat_i8):
    """Hub features: the beat arrives as int8 (q = 255 v - 128); rf_features() undoes that in float32."""
    b = (beat_i8[:, ::6].astype(np.int32) + 128).astype(np.float32) / np.float32(255.0)
    return np.hstack([np.asarray(rr, np.float32), b]).astype(np.float32)


# ----------------------------------------------------------------------------- export
def floor_f32(t):
    """Largest float32 <= t: then (x <= t) == (x <= floor_f32(t)) for every float32 x, as sklearn compares."""
    f = np.float32(t)
    return f if float(f) <= t else np.nextafter(f, np.float32(-np.inf))


def flatten(rf):
    """One node table for the whole forest. Leaves hold their class shares as u16 (x 65535)."""
    classes = list(rf.classes_)
    roots, feat, thr, left, right, leaves = [], [], [], [], [], []
    for est in rf.estimators_:
        t = est.tree_
        base = len(feat)
        roots.append(base)
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                v = t.value[i][0].astype(np.float64)
                v = v / max(v.sum(), 1e-12)
                p = np.zeros(C.N_CLASSES)
                for k, c in enumerate(classes):
                    p[int(c)] = v[k]
                leaves.append(np.round(p * 65535).astype(np.uint16))
                feat.append(-1)
                thr.append(np.float32(0))
                left.append(len(leaves) - 1)
                right.append(0)
            else:
                feat.append(int(t.feature[i]))
                thr.append(floor_f32(float(t.threshold[i])))
                left.append(int(t.children_left[i]))
                right.append(int(t.children_right[i]))
    if max(left + right) > 65535 or len(leaves) > 65535:
        raise SystemExit("forest too large for u16 indices: use fewer trees or less depth")
    return dict(roots=np.array(roots, np.uint32), feat=np.array(feat, np.int8), thr=np.array(thr, np.float32),
                left=np.array(left, np.uint16), right=np.array(right, np.uint16), leaves=np.array(leaves, np.uint16))


def predict_flat(F, x):
    """Exactly what rf_predict() does in C (u32 vote sums, first class wins a tie)."""
    out, conf = np.empty(len(x), int), np.empty(len(x), np.float32)
    for j, f in enumerate(x):
        s = np.zeros(C.N_CLASSES, np.uint64)
        for base in F["roots"]:
            i = 0
            while F["feat"][base + i] >= 0:
                i = F["left"][base + i] if f[F["feat"][base + i]] <= F["thr"][base + i] else F["right"][base + i]
            s += F["leaves"][F["left"][base + i]]
        out[j] = int(np.argmax(s))
        conf[j] = np.float32(s[out[j]]) / np.float32(65535.0 * len(F["roots"]))
    return out, conf


def write_header(F, info):
    def arr(name, ctype, a, per=12, fmt=str):
        items = [fmt(v) for v in a]
        lines = [",".join(items[i:i + per]) for i in range(0, len(items), per)]
        return f"static const {ctype} {name}[{len(a)}] = {{\n" + ",\n".join(lines) + "\n};\n"

    leaves = ",\n".join("{" + ",".join(str(int(v)) for v in row) + "}" for row in F["leaves"])
    size = F["feat"].nbytes + F["thr"].nbytes + F["left"].nbytes + F["right"].nbytes + F["leaves"].nbytes + F["roots"].nbytes
    txt = (f"// Shadow model: random forest written by training/17_rf_shadow.py on {C.now()}.\n"
           f"// {info}\n// {len(F['roots'])} trees, {len(F['feat'])} nodes, {len(F['leaves'])} leaves, "
           f"{size / 1024:.1f} kB of flash. Features: rf_shadow.h.\n#pragma once\n#include <stdint.h>\n"
           f"#define RF_N_TREES {len(F['roots'])}\n#define RF_N_CLASSES {C.N_CLASSES}\n"
           + arr("rf_root", "uint32_t", F["roots"])
           + arr("rf_feat", "int8_t", F["feat"])
           + arr("rf_thr", "float", F["thr"], fmt=lambda v: repr(float(v)) + "f")
           + arr("rf_left", "uint16_t", F["left"])
           + arr("rf_right", "uint16_t", F["right"])
           + f"static const uint16_t rf_leaf[{len(F['leaves'])}][RF_N_CLASSES] = {{\n{leaves}\n}};\n")
    open(HEADER, "w").write(txt)
    return size


def c_check(x, want):
    """Build stream_fw/test/rf_check.c with the new header and compare its classes with predict_flat()."""
    cc = __import__("shutil").which("gcc") or __import__("shutil").which("clang")
    if not cc:
        print("  no gcc on PATH: C check skipped")
        return None
    exe = os.path.join(tempfile.gettempdir(), "rf_check" + (".exe" if os.name == "nt" else ""))
    subprocess.run([cc, "-std=c11", "-O2", f"-I{ECG}", os.path.join(STREAM, "test", "rf_check.c"),
                    os.path.join(ECG, "rf_shadow.c"), "-o", exe], check=True)
    inp = os.path.join(tempfile.gettempdir(), "rf_check_in.bin")
    np.asarray(x, np.float32).tofile(inp)
    out = subprocess.run([exe, inp], capture_output=True, text=True, check=True).stdout.split()
    got = np.array([int(v) for v in out])
    same = int(np.sum(got == want))
    print(f"  C code against this script: {same} / {len(want)} beats identical")
    return same == len(want)


# ----------------------------------------------------------------------------- DS2 on hub-cut beats
def ds2_hub(a):
    s3 = importlib.import_module("10_s3_check")
    ev = importlib.import_module("06_evaluate")
    m = ev.Model(a.tflite)
    opath = os.path.join(C.RESULTS, "offsets.json")
    offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    rows = []
    for rec in C.DS2:
        log = os.path.join(a.work, f"sim_{rec}.txt")
        if not os.path.exists(log) or "X," not in open(log).read(4_000_000):
            log = s3.run_record(rec, a.work, a.data_dir, [])
        _, xs, ms = s3.parse(log)
        n = np.array([x[0] for x in xs])
        beat = np.stack([x[3] for x in xs])
        rr = np.array([x[2] for x in xs], np.float32)
        inp = {"beat": ((beat.astype(np.float32) + 128) / 255.0)[..., None], "rr": rr}
        cnn = ev.decide(m.proba(inp), offsets)
        mn = np.array([v[0] for v in ms])
        k = s3.match(n, mn, int(0.15 * 360))
        truth = np.where(k >= 0, np.array([v[1] for v in ms])[np.maximum(k, 0)], -1)
        keep = (n >= 10 * 360) & (truth >= 0)
        rows.append((feats_int8(rr, beat)[keep], cnn[keep], truth[keep]))
        print(f"  {rec}: {int(keep.sum())} beats")
    return [np.concatenate(z) for z in zip(*rows)]


def agreement_report(cnn, rf, y):
    agree = cnn == rf
    alarm = np.isin(cnn, [1, 2, 3])
    right = cnn == y
    r = dict(beats=int(len(y)), agree=float(agree.mean()),
             cnn_right_when_agree=float(right[agree].mean()) if agree.any() else 0.0,
             cnn_right_when_differ=float(right[~agree].mean()) if (~agree).any() else 0.0,
             rf_right_when_differ=float((rf == y)[~agree].mean()) if (~agree).any() else 0.0,
             cnn_alarms=int(alarm.sum()), alarms_confirmed=int((alarm & agree).sum()),
             alarm_right_confirmed=float(right[alarm & agree].mean()) if (alarm & agree).any() else 0.0,
             alarm_right_unconfirmed=float(right[alarm & ~agree].mean()) if (alarm & ~agree).any() else 0.0)
    for c, name in ((1, "S"), (2, "V")):
        sel = cnn == c
        r[f"{name}_calls"] = int(sel.sum())
        r[f"{name}_right_confirmed"] = float(right[sel & agree].mean()) if (sel & agree).any() else 0.0
        r[f"{name}_right_unconfirmed"] = float(right[sel & ~agree].mean()) if (sel & ~agree).any() else 0.0
        r[f"{name}_confirmed"] = int((sel & agree).sum())
    return r


def show_agreement(r):
    print(f"  agree on {100 * r['agree']:.1f} % of {r['beats']} beats")
    print(f"  CNN right: {100 * r['cnn_right_when_agree']:.1f} % when the forest agrees, "
          f"{100 * r['cnn_right_when_differ']:.1f} % when it differs (forest right then: {100 * r['rf_right_when_differ']:.1f} %)")
    print(f"  CNN alarm calls (S, V, F): {r['cnn_alarms']}, confirmed by the forest: {r['alarms_confirmed']}; "
          f"right {100 * r['alarm_right_confirmed']:.1f} % when confirmed, {100 * r['alarm_right_unconfirmed']:.1f} % when not")
    for n in "SV":
        print(f"    {n} calls {r[n + '_calls']}: confirmed {r[n + '_confirmed']}, right {100 * r[n + '_right_confirmed']:.1f} % "
              f"confirmed / {100 * r[n + '_right_unconfirmed']:.1f} % not")


# ----------------------------------------------------------------------------- main
def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.choice(5, n, p=[0.8, 0.07, 0.08, 0.03, 0.02])
    rr = np.abs(rng.normal(0.8, 0.1, (n, 4))).astype(np.float32)
    rr[y == 1, 0] *= 0.6
    rr[y == 1, 2] *= 0.6
    beat = rng.normal(0.4, 0.1, (n, 187)).astype(np.float32)
    beat[y == 2, 10:40] += 0.4
    beat[y == 3, 10:40] += 0.2
    return np.clip(beat, 0, 1), rr, y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trees", type=int, default=60)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--leaf", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--work", default=os.path.join(C.DATA, "s3_check"))
    a = p.parse_args()
    from sklearn.ensemble import RandomForestClassifier

    t0 = time.time()
    if a.smoke:
        bt, rt, yt = synthetic(6000, 0)
        bv, rv, yv = synthetic(2000, 1)
        trf, vaf = feats_float(rt, bt), feats_float(rv, bv)
    else:
        d = C.load_dataset()
        tr, va = C.subset(d, "train"), C.subset(d, "val")
        trf, yt = feats_float(tr["rr"], tr["X"]), tr["y"]
        vaf, yv = feats_float(va["rr"], va["X"]), va["y"]
    rf = RandomForestClassifier(n_estimators=a.trees, max_depth=a.depth, min_samples_leaf=a.leaf, n_jobs=-1,
                                class_weight="balanced_subsample", random_state=0)
    rf.fit(trf, yt)
    F = flatten(rf)
    size = write_header(F, f"trees {a.trees}, depth {a.depth}, min leaf {a.leaf}, trained on "
                           f"{'synthetic data' if a.smoke else 'the training records'} ({len(yt)} beats)")
    print(f"forest: {a.trees} trees, {len(F['feat'])} nodes, {size / 1024:.1f} kB -> {HEADER}")

    sk = rf.predict(vaf)
    flat, _ = predict_flat(F, vaf)
    print(f"  export against scikit-learn: {100 * np.mean(sk == flat):.2f} % of {len(vaf)} validation beats identical")
    s_val = C.scores(yv, flat)
    C.print_scores("forest, validation (exported model)", s_val)
    c_ok = c_check(vaf[:3000], flat[:3000])
    out = dict(trees=a.trees, depth=a.depth, leaf=a.leaf, nodes=int(len(F["feat"])), kb=round(size / 1024, 1),
               export_matches_sklearn=float(np.mean(sk == flat)), c_matches=c_ok, val=s_val, date=C.now())

    if not a.smoke:
        print("\nDS2, beats cut by the hub's C code (host_stream sim logs):")
        x, cnn, y = ds2_hub(a)
        rfp, _ = predict_flat(F, x)
        s_cnn, s_rf = C.scores(y, cnn), C.scores(y, rfp)
        print(f"  CNN    : macro-F1 {s_cnn['macro_f1']:.3f}  mean F1 N,S,V {s_cnn['nsv_f1']:.3f}")
        print(f"  forest : macro-F1 {s_rf['macro_f1']:.3f}  mean F1 N,S,V {s_rf['nsv_f1']:.3f}")
        r = agreement_report(cnn, rfp, y)
        show_agreement(r)
        out.update(ds2_cnn=s_cnn, ds2_rf=s_rf, ds2_agreement=r)
    path = os.path.join(C.RESULTS, "rf_shadow.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwrote {path} ({time.time() - t0:.0f} s). Rebuild the hub: the shadow model is in rf_model.h.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
