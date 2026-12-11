#!/usr/bin/env python3
"""Independent test of the irregular-rhythm (possible AF) screen on the MIT-BIH Atrial Fibrillation Database.

The hand-tuned rule and the learned model (18_rhythm_ml.py) were both tuned on DS1, which has only two AF
records, and two learned-model versions behaved very differently on DS2. DS2 has now been seen, so it
cannot settle which method is better. This database has played no part in any choice: 23 long recordings
(about 10 h each) with cardiologist-marked rhythm, mostly from people with paroxysmal AF.

Both methods run exactly as on the hub (rhythm.c, mirrored by 18_rhythm_ml.py), on the RR intervals of the
database's beat annotations. Nothing is tuned here. The database marks beats but does not classify them,
so every beat counts as N: the rule then works on all RR intervals (no V beats to leave out), and the
learned model's "share of S calls" feature is held at its training mean, so it adds nothing either way.

  python 19_afdb_check.py                         # rule + the learned model at its saved operating points
  python 19_afdb_check.py --points 0.9,16,24 0.99,20,48     # learned model: p threshold, enter, exit
  python 19_afdb_check.py --smoke                 # synthetic records, no download: tests the scoring

Needs: wfdb (reads the annotations from PhysioNet: a few MB, kept in data/afdb), results/rhythm_ml.json
(the learned model's weights, from 18_rhythm_ml.py). Writes results/afdb_check.json.

Scores, per method: AF beats Se / +P / F1 (flutter left out), AF episodes of 30 s or more caught (an alert
on at any time during the episode), false AF alerts per hour (an alert whose flagged stretch overlaps no
AF), and the AF burden error per record (flagged share of time minus true AF share).
"""
import argparse
import importlib
import json
import math
import os
import sys

import numpy as np

import common as C

ml = importlib.import_module("18_rhythm_ml")
F32 = np.float32
RULE = dict(name="rule", nrmssd=0.15, pdiff=0.60, enter=20, exit=32)


# ----------------------------------------------------------------------------- data
def records(data_dir):
    import wfdb
    os.makedirs(data_dir, exist_ok=True)
    try:
        recs = wfdb.get_record_list("afdb")
    except Exception:  # offline: whatever is already downloaded
        recs = sorted({f.split(".")[0] for f in os.listdir(data_dir) if f.endswith(".atr")})
    return [str(r) for r in recs]


def load(rec, data_dir):
    """Beat sample indices (corrected QRS annotations when the record has them), RR (s) and rhythm per beat."""
    import wfdb
    out = {}
    for ext in ("qrsc", "qrs", "atr"):
        local = os.path.join(data_dir, f"{rec}.{ext}")
        if not os.path.exists(local):
            try:
                wfdb.dl_files("afdb", data_dir, [f"{rec}.{ext}"])
            except Exception:
                continue
        try:
            out[ext] = wfdb.rdann(os.path.join(data_dir, rec), ext)
        except Exception:
            pass
    if "atr" not in out or not ("qrsc" in out or "qrs" in out):
        return None
    q = out.get("qrsc") or out["qrs"]
    fs = float(q.fs or 250)
    beats = np.asarray(q.sample, np.int64)
    beats = beats[np.r_[True, np.diff(beats) > 0]]
    a = out["atr"]
    starts, rhy = [0], ["other"]
    for s, aux in zip(a.sample, a.aux_note):
        lab = (aux or "").strip("\x00 ")
        if lab.startswith("("):
            starts.append(int(s))
            rhy.append("AF" if lab.startswith("(AFIB") else "AFL" if lab.startswith("(AFL") else "other")
    rhythm = np.array(rhy)[np.searchsorted(np.array(starts), beats, side="right") - 1]
    pre = np.r_[0.0, np.diff(beats) / fs].astype(np.float32)
    n360 = (beats * 360.0 / fs).astype(np.int64)  # stream index at 360 Hz, as the hub counts
    return dict(rec=rec, n=n360, t=beats / fs, pre=pre, pred=np.zeros(len(beats), int), rhythm=rhythm,
                keep=beats / fs >= 10.0, qrs="qrsc" if "qrsc" in out else "qrs")


# ----------------------------------------------------------------------------- the two methods
def rule_z(tr):
    """The rule as a per-beat score: +1 when both thresholds pass (rhythm.c irregularity()), else -1."""
    valid, ok, f = tr
    z = np.full(len(valid), -1.0, np.float32)
    irr = ok & (f[:, 0] > F32(RULE["nrmssd"])) & (f[:, 1] > F32(RULE["pdiff"]))
    z[irr] = 1.0
    return z


def ml_z(tr, mdl):
    """The learned model, with the share-of-S feature at its training mean (no beat classes here)."""
    valid, ok, f = tr
    f = f.copy()
    f[:, 6] = F32(mdl["mu"][6])
    return ml.zs((valid, ok, f), mdl)


# ----------------------------------------------------------------------------- scoring
def episodes(rhythm, t, min_s=30.0):
    """AF episodes (start, end index) of at least min_s seconds."""
    af = rhythm == "AF"
    out, i = [], 0
    while i < len(af):
        if af[i]:
            j = i
            while j + 1 < len(af) and af[j + 1]:
                j += 1
            if t[j] - t[i] >= min_s:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def score_record(d, flag):
    k = d["keep"] & (d["rhythm"] != "AFL")
    af = d["rhythm"] == "AF"
    tp, fp, fn = int(np.sum(flag & af & k)), int(np.sum(flag & ~af & k)), int(np.sum(~flag & af & k))
    eps = episodes(d["rhythm"], d["t"])
    caught = sum(1 for i, j in eps if flag[i:j + 1].any())
    # flagged stretches: false if none of their beats is AF (flutter counts as AF-like, not false)
    false_alerts, i = 0, 0
    afx = (d["rhythm"] == "AF") | (d["rhythm"] == "AFL")
    while i < len(flag):
        if flag[i]:
            j = i
            while j + 1 < len(flag) and flag[j + 1]:
                j += 1
            if not afx[i:j + 1].any():
                false_alerts += 1
            i = j + 1
        else:
            i += 1
    dur = np.r_[np.diff(d["t"]), 0.0]
    burden_true = float(np.sum(dur[af]) / max(np.sum(dur), 1e-9))
    burden_flag = float(np.sum(dur[flag]) / max(np.sum(dur), 1e-9))
    return dict(tp=tp, fp=fp, fn=fn, episodes=len(eps), caught=caught, false_alerts=false_alerts,
                hours=float((d["t"][-1] - d["t"][0]) / 3600), burden_true=burden_true, burden_flag=burden_flag)


def total(per):
    tp, fp, fn = (sum(p[k] for p in per.values()) for k in ("tp", "fp", "fn"))
    se, pp = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    hours = sum(p["hours"] for p in per.values())
    eps, caught = sum(p["episodes"] for p in per.values()), sum(p["caught"] for p in per.values())
    fa = sum(p["false_alerts"] for p in per.values())
    err = [abs(p["burden_flag"] - p["burden_true"]) for p in per.values()]
    with_af = [r for r, p in per.items() if p["episodes"]]
    return dict(af_se=se, af_pp=pp, af_f1=2 * se * pp / max(se + pp, 1e-9), episodes=eps, caught=caught,
                false_alerts=fa, false_per_h=fa / max(hours, 1e-9), hours=hours,
                burden_err_median=float(np.median(err)) if err else 0.0,
                patients=len(with_af), patients_alerted=sum(1 for r in with_af if per[r]["caught"]))


def show(name, r):
    print(f"  {name:22s} AF beats Se {r['af_se']:.3f} +P {r['af_pp']:.3f} F1 {r['af_f1']:.3f} | episodes caught "
          f"{r['caught']}/{r['episodes']} | patients {r['patients_alerted']}/{r['patients']} | false alerts "
          f"{r['false_alerts']} ({r['false_per_h']:.2f}/h) | burden error {100 * r['burden_err_median']:.1f} pts")


# ----------------------------------------------------------------------------- smoke data
def synth(rec, seed):
    d = ml.synth(rec, seed, 0.4)
    d["t"] = d["n"] / 360.0
    d["pred"] = np.zeros(len(d["pre"]), int)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points", nargs="*", help="learned-model operating points p,enter,exit (default: the saved one "
                                               "and both versions tried on 10 Dec)")
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "afdb"))
    p.add_argument("--model", default=os.path.join(C.RESULTS, "rhythm_ml.json"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    if a.smoke:
        mdl = dict(mu=np.full(7, 0.1, np.float32), sd=np.full(7, 0.1, np.float32),
                   w=np.array([0, 2, 0, 0, 1, -1, 0], np.float32), b=F32(-1))
        data = [synth(9500 + i, 500 + i) for i in range(4)]
        saved = None
    else:
        if not os.path.exists(a.model):
            raise SystemExit(f"{a.model} not found: run 18_rhythm_ml.py first")
        js = json.load(open(a.model))
        mdl = {k: np.array(v, np.float32) for k, v in js["model"].items()}
        saved = (js["p"], js["enter"], js["exit"])
        print("reading the MIT-BIH Atrial Fibrillation Database annotations (PhysioNet, first run only) ...")
        data = []
        for rec in records(a.data_dir):
            d = load(rec, a.data_dir)
            if d is None:
                print(f"  {rec}: no beat annotations, skipped")
                continue
            data.append(d)
            af_h = float(np.sum(np.r_[np.diff(d["t"]), 0][d["rhythm"] == "AF"]) / 3600)
            print(f"  {rec}: {len(d['pre'])} beats ({d['qrs']}), {(d['t'][-1] - d['t'][0]) / 3600:.1f} h, AF {af_h:.1f} h")
    pts = [tuple(float(x) if i == 0 else int(x) for i, x in enumerate(s.split(","))) for s in a.points] if a.points else \
        sorted({(0.9, 16, 24), (0.99, 20, 48)} | ({saved} if saved else set()))

    traces = [ml.trace(d["pre"], d["pred"]) for d in data]
    methods = [("rule (hub default)", [rule_z(t) for t in traces], 0.0, RULE["enter"], RULE["exit"])]
    zl = [ml_z(t, mdl) for t in traces]
    for pz, en, ex in pts:
        methods.append((f"learned p>{pz} {en}/{ex}", zl, F32(math.log(pz / (1 - pz))), en, ex))

    print(f"\n{len(data)} records, {sum(d['t'][-1] - d['t'][0] for d in data) / 3600:.0f} h; nothing tuned here:")
    out = {"records": [d["rec"] for d in data], "methods": {}, "date": C.now()}
    for name, zz, zt, en, ex in methods:
        per = {}
        for d, t, z in zip(data, traces, zz):
            flag, _ = ml.monitor(t, z, zt, en, ex, d["n"])
            per[str(d["rec"])] = score_record(d, flag)
        r = total(per)
        show(name, r)
        out["methods"][name] = dict(r, per_record=per, enter=en, exit=ex)
    print("\n  record  AF h   " + "  ".join(f"{n[:14]:>14s}" for n, *_ in methods) + "   (AF episodes caught / false alerts)")
    for d in data:
        af_h = float(np.sum(np.r_[np.diff(d["t"]), 0][d["rhythm"] == "AF"]) / 3600)
        cells = [out["methods"][n]["per_record"][str(d["rec"])] for n, *_ in methods]
        print(f"  {str(d['rec']):>6s} {af_h:5.1f}   " + "  ".join(f"{c['caught']:>6d}/{c['episodes']:<3d} {c['false_alerts']:>3d} " for c in cells))
    path = os.path.join(C.RESULTS, "afdb_check.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
