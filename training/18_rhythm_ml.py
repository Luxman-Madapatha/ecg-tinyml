#!/usr/bin/env python3
"""Multi-model pipeline, part 2: a LEARNED irregular-rhythm (possible AF) model in place of the hand-tuned rule.

The rule in rhythm.c flags AF when two numbers over the last 16 RR intervals pass two thresholds
(RMSSD / mean > 0.15, share of RR changes > 10 % above 0.60). This script learns the decision instead:
a logistic regression on 7 features of the same RR window plus the share of S calls, with the same
enter / exit hysteresis. Small enough for plain C (7 weights), no TFLM.

Features (rhythm.c ml_logit(), mirrored here in float32): RMSSD / mean, share of |dRR| > 10 % and > 25 % of
the mean, SD / mean, (max - min) / mean, mean RR (s), share of S calls among the last 16 beats.

Method, as for the rule (12_rhythm_check.py):
  - features from the beats the hub cuts (host_stream sim logs) and the INT8 model's classes for them;
    truth from the MIT-BIH rhythm annotations ('(AFIB'; flutter left out of the score);
  - threshold and enter / exit chosen on DS1 only, each DS1 record scored by a model trained WITHOUT it
    (leave-one-record-out), objective = AF beat F1 - 0.02 x AF alerts in records without AF;
  - final model trained on all of DS1; DS2 scored once, next to the rule.

  python 18_rhythm_ml.py                 # train, tune on DS1, score DS2 against the rule, write the C header
  python 18_rhythm_ml.py --verify 221    # the C code (host_stream --af-ml) equals this script, event by event
  python 18_rhythm_ml.py --adopt         # same as the first, and make the learned model the hub's default
  python 18_rhythm_ml.py --smoke         # synthetic RR sequences, no MIT-BIH / TensorFlow: tests the C mirror

Writes stream_fw/components/ecg_stream/rhythm_ml_model.h and results/rhythm_ml.json. On the hub, key y
switches between the rule and the learned model (EVT,models shows which); rebuild after this script.
"""
import argparse
import importlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import common as C

STREAM = os.path.join(C.ROOT, "stream_fw")
ECG = os.path.join(STREAM, "components", "ecg_stream")
DSP = os.path.join(C.ROOT, "analog_fw", "components", "ecg_dsp")
HEADER = os.path.join(ECG, "rhythm_ml_model.h")
NAMES = ["rmssd_mean", "share_d10", "share_d25", "sd_mean", "range_mean", "mean_rr", "share_S"]
WIN, PAUSE = 16, 2.0
F32 = np.float32


# ----------------------------------------------------------------------------- the C features, in float32
def features(rr, cls):
    """rr: valid RR intervals so far (float32, oldest first); cls: classes of the last beats. As ml_logit()."""
    m = min(len(rr), WIN)
    x = rr[-m:]
    mean, mn, mx = F32(0), F32(1e9), F32(0)
    for v in x:
        mean = F32(mean + v)
        mn = v if v < mn else mn
        mx = v if v > mx else mx
    mean = F32(mean / F32(m))
    ss = var = F32(0)
    b10 = b25 = 0
    for i in range(m):
        e = F32(x[i] - mean)
        var = F32(var + F32(e * e))
        if i == 0:
            continue
        d = F32(x[i] - x[i - 1])
        ss = F32(ss + F32(d * d))
        b10 += abs(d) > F32(F32(0.10) * mean)
        b25 += abs(d) > F32(F32(0.25) * mean)
    k = cls[-WIN:]
    seen = sum(1 for c in k if c >= 0)
    s = sum(1 for c in k if c == 1)
    return np.array([F32(np.sqrt(F32(ss / F32(m - 1))) / mean), F32(F32(b10) / F32(m - 1)), F32(F32(b25) / F32(m - 1)),
                     F32(np.sqrt(F32(var / F32(m))) / mean), F32(F32(mx - mn) / mean), mean,
                     F32(F32(s) / F32(seen)) if seen else F32(0)], np.float32)


def logit(f, mdl):
    z = F32(mdl["b"])
    for i in range(len(f)):
        z = F32(z + F32(F32(mdl["w"][i]) * F32(F32(f[i] - F32(mdl["mu"][i])) / F32(mdl["sd"][i]))))
    return z


def trace(pre, pred):
    """Walk one record as rh_beat() does: which beats are valid, and the features at each valid beat
    with at least RH_WIN / 2 intervals. These do not depend on the decision, so they are computed once."""
    rr, cls, prev = [], [], -2
    valid = np.zeros(len(pre), bool)
    ok = np.zeros(len(pre), bool)
    feats = np.zeros((len(pre), len(NAMES)), np.float32)
    for i, (r, c) in enumerate(zip(pre, pred)):
        c = int(c)
        cls.append(c)
        if 0.2 < r <= PAUSE and c != 2 and prev not in (2, -2):
            rr.append(F32(r))
            valid[i] = True
            if len(rr) >= WIN // 2:
                ok[i] = True
                feats[i] = features(rr, cls)
        prev = c
    return valid, ok, feats


def monitor(tr, z, zthr, enter, exit_, n):
    """The hysteresis on top of the per-beat decision: AF flag per beat and the AF_START / AF_END events."""
    valid, ok = tr[0], tr[1]
    flag, events = np.zeros(len(valid), bool), []
    above = below = 0
    af = False
    for i in np.flatnonzero(valid):
        irr = ok[i] and z[i] > zthr
        if irr:
            above, below = above + 1, 0
        else:
            below, above = below + 1, 0
        if not af and above >= enter:
            af = True
            events.append((int(n[i]), "AF_START"))
        elif af and below >= exit_:
            af = False
            events.append((int(n[i]), "AF_END"))
        flag[i] = af
    # the flag holds between valid beats too
    last = False
    for i in range(len(valid)):
        if valid[i]:
            last = flag[i]
        else:
            flag[i] = last
    return flag, events


def score(ds, runs):
    """As 12_rhythm_check.score(), from precomputed flags and events per record."""
    tp = fp = fn = 0
    s_false = s_kept = starts_nonaf = 0
    hours, per = 0.0, {}
    for d, (flag, events) in zip(ds, runs):
        k = d["keep"] & (d["rhythm"] != "AFL")
        af = d["rhythm"] == "AF"
        tp += int(np.sum(flag & af & k))
        fp += int(np.sum(flag & ~af & k))
        fn += int(np.sum(~flag & af & k))
        called_s = (d["pred"] == 1) & d["keep"] & (d["truth"] >= 0)
        s_false += int(np.sum(called_s & (d["truth"] != 1)))
        s_kept += int(np.sum(called_s & (d["truth"] != 1) & ~flag))
        hours += (d["n"][-1] - d["n"][0]) / 360 / 3600
        n_start = sum(1 for _, e in events if e == "AF_START")
        if not np.any(af):
            starts_nonaf += n_start
        per[int(d["rec"])] = dict(af_beats=int(np.sum(af & k)), flagged=int(np.sum(flag & k)), af_starts=n_start)
    se, pp = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    af_recs = [r for r, v in per.items() if v["af_beats"]]
    return dict(af_se=se, af_pp=pp, af_f1=2 * se * pp / max(se + pp, 1e-9), false_s=s_false, false_s_kept=s_kept,
                af_patients=len(af_recs), af_patients_alerted=sum(1 for r in af_recs if per[r]["af_starts"]),
                false_af_starts_in_non_af_records=starts_nonaf, hours=hours, per_record=per)


def show(title, r):
    cut = 100 * (1 - r["false_s_kept"] / r["false_s"]) if r["false_s"] else 0
    print(f"  {title:8s}: AF beats Se {r['af_se']:.3f} +P {r['af_pp']:.3f} F1 {r['af_f1']:.3f} | AF patients alerted "
          f"{r['af_patients_alerted']}/{r['af_patients']} | AF alerts without AF {r['false_af_starts_in_non_af_records']} "
          f"in {r['hours']:.1f} h | false S {r['false_s']} -> {r['false_s_kept']} (-{cut:.0f} %)")


# ----------------------------------------------------------------------------- training
def fit(rows):
    """Logistic regression on standardised features. rows: list of (feats, labels)."""
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit((X - mu) / sd, y)
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), w=lr.coef_[0].astype(np.float32),
                b=np.float32(lr.intercept_[0]))


def train_rows(d, tr):
    valid, ok, feats = tr
    lab = d["rhythm"]
    m = ok & d["keep"] & (lab != "AFL")
    return feats[m], (lab[m] == "AF").astype(int)


def zs(tr, mdl):
    z = np.full(len(tr[0]), -np.inf, np.float32)
    for i in np.flatnonzero(tr[1]):
        z[i] = logit(tr[2][i], mdl)
    return z


GRID_P = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GRID_ENTER = [8, 12, 16, 20]
GRID_EXIT = [16, 24, 32, 48]


def tune(ds1, tr1):
    """Leave-one-record-out on DS1: each record's logits come from a model trained without it."""
    z_oof = []
    for j in range(len(ds1)):
        rows = [train_rows(ds1[i], tr1[i]) for i in range(len(ds1)) if i != j]
        if sum(r[1].sum() for r in rows) == 0:
            raise SystemExit("no AF beats left to train on")
        z_oof.append(zs(tr1[j], fit(rows)))
    best, table = None, []
    for p, en, ex in itertools.product(GRID_P, GRID_ENTER, GRID_EXIT):
        if ex < en:
            continue
        zt = F32(math.log(p / (1 - p)))
        runs = [monitor(tr1[j], z_oof[j], zt, en, ex, ds1[j]["n"]) for j in range(len(ds1))]
        r = score(ds1, runs)
        obj = r["af_f1"] - 0.02 * r["false_af_starts_in_non_af_records"]
        table.append((obj, p, en, ex, r["af_f1"], r["false_af_starts_in_non_af_records"]))
        if best is None or obj > best[0]:
            best = (obj, (p, en, ex), r)
    print("  best 5 on DS1, leave-one-record-out (objective = AF F1 - 0.02 x false AF alerts):")
    for row in sorted(table, key=lambda t: -t[0])[:5]:
        print("    p > %.2f  enter %2d  exit %2d   AF F1 %.3f   false alerts %d" % row[1:])
    edge = [n for n, v, lo, hi in (("p", best[1][0], GRID_P[0], GRID_P[-1]), ("enter", best[1][1], GRID_ENTER[0], GRID_ENTER[-1]),
                                   ("exit", best[1][2], GRID_EXIT[0], GRID_EXIT[-1])) if v in (lo, hi)]
    if edge:
        print(f"  note: best at the edge of the grid for {', '.join(edge)}")
    return best


def write_header(mdl, p, en, ex, adopt, info):
    z = math.log(p / (1 - p))
    arr = lambda a: ", ".join(repr(float(np.float32(v))) + "f" for v in a)
    txt = (f"// Learned irregular-rhythm model written by training/18_rhythm_ml.py on {C.now()}.\n// {info}\n"
           f"// Features: {', '.join(NAMES)} (rhythm.c ml_logit). AF when the logit > AFML_Z (p > {p}) for AFML_ENTER\n"
           f"// valid beats in a row; ends after AFML_EXIT below.\n#pragma once\n"
           f"#define AFML_N {len(NAMES)}\n#define AFML_DEFAULT_ON {1 if adopt else 0}\n"
           f"#define AFML_Z {repr(float(np.float32(z)))}f\n#define AFML_ENTER {en}\n#define AFML_EXIT {ex}\n"
           f"static const float afml_mu[AFML_N] = {{{arr(mdl['mu'])}}};\n"
           f"static const float afml_sd[AFML_N] = {{{arr(mdl['sd'])}}};\n"
           f"static const float afml_w[AFML_N] = {{{arr(mdl['w'])}}};\n"
           f"static const float afml_b = {repr(float(np.float32(mdl['b'])))}f;\n")
    open(HEADER, "w").write(txt)
    print(f"wrote {HEADER}" + ("  (the hub's default from the next build)" if adopt else "  (hub key y switches to it)"))


def show_model(mdl):
    print("  weights (on standardised features):")
    for n, w, mu in zip(NAMES, mdl["w"], mdl["mu"]):
        print(f"    {n:11s} {w:+.3f}   (mean {mu:.3f})")


# ----------------------------------------------------------------------------- C check
def c_events(pre, pred, n, p, en, ex):
    """rhythm.c with the header just written, through stream_fw/test/rhythm_check.c."""
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    exe = os.path.join(tempfile.gettempdir(), "rhythm_check" + (".exe" if os.name == "nt" else ""))
    subprocess.run([cc, "-std=c11", "-O2", f"-I{ECG}", f"-I{DSP}", os.path.join(STREAM, "test", "rhythm_check.c"),
                    os.path.join(ECG, "rhythm.c"), "-lm", "-o", exe], check=True)
    inp = os.path.join(tempfile.gettempdir(), "rhythm_check_in.txt")
    with open(inp, "w") as f:
        for a, b, c in zip(n, pre, pred):
            f.write(f"{int(a)} {float(b):.9g} {int(c)}\n")
    z = math.log(p / (1 - p))
    out = subprocess.run([exe, inp, repr(float(np.float32(z))), str(en), str(ex)], capture_output=True, text=True,
                         check=True).stdout
    return [(int(l.split(",")[0]), l.split(",")[1]) for l in out.split()]


# ----------------------------------------------------------------------------- synthetic data (--smoke)
def synth(rec, seed, af_share):
    rng = np.random.default_rng(seed)
    pre, pred, rhy = [], [], []
    t = 0
    while len(pre) < 2400:
        af = rng.random() < af_share
        for _ in range(int(rng.integers(60, 200))):
            if af:
                r = rng.uniform(0.35, 1.2)
                c = 1 if rng.random() < 0.3 else 0
            else:
                r = 0.8 * (1 + 0.03 * rng.standard_normal())
                c = 2 if rng.random() < 0.05 else 0
                if c == 2:
                    r *= 0.7
            pre.append(np.float32(r))
            pred.append(c)
            rhy.append("AF" if af else "other")
    pre = np.array(pre, np.float32)
    pre[0] = 0
    n = np.cumsum((pre * 360).astype(int)) + 360 * 11
    return dict(rec=rec, n=n, pre=pre, pred=np.array(pred), truth=np.array(pred), keep=np.ones(len(pre), bool),
                rhythm=np.array(rhy))


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify", type=int, help="record: check the C code against this script on it")
    p.add_argument("--adopt", action="store_true", help="make the learned model the hub's default")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--work", default=os.path.join(C.DATA, "s3_check"))
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)

    if a.smoke:
        ds1 = [synth(9000 + i, i, 0.35 if i < 3 else 0.0) for i in range(8)]
        ds2 = [synth(9100 + i, 100 + i, 0.4 if i < 2 else 0.0) for i in range(6)]
        rule = None
    else:
        rc = importlib.import_module("12_rhythm_check")
        ev = importlib.import_module("06_evaluate")
        m = ev.Model(a.tflite)
        opath = os.path.join(C.RESULTS, "offsets.json")
        offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
        if a.verify:
            js = json.load(open(os.path.join(C.RESULTS, "rhythm_ml.json")))
            mdl = {k: np.array(v, np.float32) for k, v in js["model"].items()}
            pz, en, ex = js["p"], js["enter"], js["exit"]
            d = rc.load(a.verify, a, m, offsets)
            tr = trace(d["pre"], d["pred"])
            _, py_ev = monitor(tr, zs(tr, mdl), F32(math.log(pz / (1 - pz))), en, ex, d["n"])
            s3 = importlib.import_module("10_s3_check")
            if os.path.exists(s3.EXE):
                os.remove(s3.EXE)  # rebuild with the new rhythm_ml_model.h
            preds = os.path.join(a.work, f"preds_{a.verify}.txt")
            open(preds, "w").write("\n".join(C.LABELS[c] for c in d["pred"]) + "\n")
            img = os.path.join(a.work, str(a.verify), "ecg_record.bin")
            z = repr(float(np.float32(math.log(pz / (1 - pz)))))
            out = subprocess.run([s3.build_host(), "--image", img, "--preds", preds, "--af-ml", "1", "--af-ml-z", z,
                                  "--af-enter", str(en), "--af-exit", str(ex), "--sq", "0"],
                                 capture_output=True, text=True, check=True).stdout
            c_ev = [(int(l.split(",")[1]), l.split(",")[2]) for l in out.splitlines()
                    if l.startswith("W,") and l.split(",")[2].startswith("AF_")]
            print(f"record {a.verify}: C {len(c_ev)} AF events, Python {len(py_ev)}; identical: {c_ev == py_ev}")
            for x, y in itertools.zip_longest(c_ev[:8], py_ev[:8]):
                print(f"  C {x}   Python {y}")
            return 0
        print("loading DS1 and DS2 (sim logs from 10_s3_check / 12_rhythm_check; made on the first run) ...")
        ds1 = [rc.load(r, a, m, offsets) for r in C.DS1]
        ds2 = [rc.load(r, a, m, offsets) for r in C.DS2]
        rule = (0.15, 0.60, 20, 32)

    tr1 = [trace(d["pre"], d["pred"]) for d in ds1]
    tr2 = [trace(d["pre"], d["pred"]) for d in ds2]
    print("\nchoosing the threshold and enter / exit on DS1:")
    _, (pz, en, ex), r1 = tune(ds1, tr1)
    mdl = fit([train_rows(d, t) for d, t in zip(ds1, tr1)])
    show_model(mdl)
    zt = F32(math.log(pz / (1 - pz)))
    runs2 = [monitor(t, zs(t, mdl), zt, en, ex, d["n"]) for d, t in zip(ds2, tr2)]
    r2 = score(ds2, runs2)
    print(f"\nDS2 (scored once), learned model p > {pz}, enter {en}, exit {ex}:")
    show("learned", r2)
    out = dict(p=pz, enter=en, exit=ex, features=NAMES,
               model={k: np.asarray(v, np.float32).tolist() for k, v in mdl.items()}, ds1_loo=r1, ds2=r2, date=C.now())
    if rule:
        rr2 = rc.score(ds2, rule)
        show("rule", dict(rr2, af_patients=sum(1 for v in rr2["per_record"].values() if v["af_beats"]),
                          af_patients_alerted=sum(1 for v in rr2["per_record"].values() if v["af_beats"] and v["af_starts"])))
        out["ds2_rule"] = {k: v for k, v in rr2.items() if k != "per_record"}
    write_header(mdl, pz, en, ex, a.adopt, f"p > {pz}, enter {en}, exit {ex}; trained on "
                 f"{'synthetic data' if a.smoke else 'DS1 (22 records)'}")
    if a.smoke:
        d = ds2[0]
        c_ev = c_events(d["pre"], d["pred"], d["n"], pz, en, ex)
        py_ev = runs2[0][1]
        print(f"\nC code against this script (synthetic record): C {len(c_ev)} AF events, Python {len(py_ev)}; "
              f"identical: {c_ev == py_ev}")
        out["c_matches"] = c_ev == py_ev
    path = os.path.join(C.RESULTS, "rhythm_ml.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"wrote {path}")
    if not a.smoke:
        print("next: python 18_rhythm_ml.py --verify 221   (C == this script), then rebuild the hub; key y switches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
