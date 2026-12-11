#!/usr/bin/env python3
"""Section 2, step 8: how accuracy falls with noise.

Uses the DS2 noise simulations that 15_sqi_check.py made (real MIT-BIH records with NSTDB electrode-motion
(em) and muscle (ma) noise mixed in at 18, 12, 6 and 0 dB SNR, 60 s per stretch, in every record), with the
INT8 model's classes it cached. For each noise type and level, and for the clean stretches, it scores:

  detection    Se / +P of the hub's R-peaks against the annotated beats (150 ms window)
  classes      F1 per class and mean F1 (N, S, V) of the detected beats
  gate         the share of beats the signal-quality gate (feature 4) marks '~', and the mean F1 of the beats
               it keeps: what a user of the monitor actually sees

  python 16_snr_check.py              # DS2 (run 15_sqi_check.py first; it makes and caches the simulations)
  python 16_snr_check.py --smoke      # synthetic records from 15_sqi_check.py --smoke (pipeline test only)

Writes results/snr_check.json and results/snr_check.png (if matplotlib is installed).
"""
import argparse
import importlib
import json
import os

import numpy as np

import common as C

sq = importlib.import_module("15_sqi_check")
s3 = importlib.import_module("10_s3_check")
FS = 360
LEVELS = [18, 12, 6, 0]


def collect(recs, p):
    """Per group ('clean', 'em18', ...): true labels and predictions of detected beats, gate flags, misses."""
    g = {}
    for r in recs:
        sqb = sq.beat_flags(r.xn, r.q, sq.decide(r.q, p)["bad"]) & 1
        bl = r.beat_lab()
        # annotated beats per group (for sensitivity), and which of them were detected
        k = s3.match(r.xn, r.mn, int(0.15 * FS))
        found = np.zeros(len(r.mn), bool)
        found[k[k >= 0]] = True
        bi = np.searchsorted(r.q["n"], r.mn, side="right") - 1
        mlab = r.lab[np.clip(bi, 0, len(r.lab) - 1)]
        clean_ok = r.clean_mask[np.clip(bi, 0, len(r.lab) - 1)]
        for name in set(r.lab):
            if name not in ("clean",) and not name.startswith(("em", "ma")):
                continue
            d = g.setdefault(name, dict(y=[], p=[], gated=[], true=0, found=0, extra=0))
            sel = bl == name
            if name == "clean":  # clean time only where 15_sqi_check scores it (not just after a stretch, not '~'-annotated)
                bbi = np.searchsorted(r.q["n"], r.xn, side="right") - 1
                sel &= r.clean_mask[np.clip(bbi, 0, len(r.lab) - 1)]
            det = sel & (r.truth_lab >= 0) & (r.xn >= 10 * FS)
            d["y"] += list(r.truth_lab[det])
            d["p"] += list(r.pred[det])
            d["gated"] += list(sqb[det].astype(bool))
            d["extra"] += int(np.sum(sel & (r.truth_lab < 0) & (r.xn >= 10 * FS)))
            msel = (mlab == name) & (r.mn >= 10 * FS)
            if name == "clean":
                msel &= clean_ok
            d["true"] += int(msel.sum())
            d["found"] += int((msel & found).sum())
    out = {}
    for name, d in g.items():
        y, pr, gt = np.array(d["y"], int), np.array(d["p"], int), np.array(d["gated"], bool)
        if not len(y):
            continue
        s = C.scores(y, pr)
        kept = C.scores(y[~gt], pr[~gt]) if (~gt).sum() else None
        out[name] = dict(beats=int(len(y)), se_det=d["found"] / max(d["true"], 1),
                         pp_det=len(y) / max(len(y) + d["extra"], 1), nsv_f1=s["nsv_f1"], macro_f1=s["macro_f1"],
                         f1_N=s["f1_N"], f1_S=s["f1_S"], f1_V=s["f1_V"], se_V=s["se_V"], pp_V=s["pp_V"],
                         gated=float(gt.mean()), nsv_f1_kept=kept["nsv_f1"] if kept else None,
                         n_V=int(np.sum(y == 2)), n_S=int(np.sum(y == 1)))
    return out


def show(res):
    print("\n  signal   beats   det Se   det +P   F1 N    F1 S    F1 V   mean NSV   gated   mean NSV kept")
    order = ["clean"] + [f"{t}{lv}" for t in ("em", "ma") for lv in LEVELS]
    for name in order:
        if name not in res:
            continue
        v = res[name]
        kept = f"{v['nsv_f1_kept']:.3f}" if v["nsv_f1_kept"] is not None else "  -  "
        print(f"  {name:7s} {v['beats']:6d}   {v['se_det']:.3f}    {v['pp_det']:.3f}   {v['f1_N']:.3f}   {v['f1_S']:.3f}   "
              f"{v['f1_V']:.3f}   {v['nsv_f1']:.3f}     {100 * v['gated']:5.1f} %   {kept}")
    print("  (S and V F1 per noise level rest on few beats: see n_S / n_V in the json)")


def plot(res, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot")
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    xs = LEVELS[::-1] + [24]  # 'clean' drawn at 24 dB
    for t, col in (("em", "#b83a3a"), ("ma", "#3b6ea8")):
        for k, (key, title) in enumerate((("nsv_f1", "Mean F1 (N, S, V), all detected beats"),
                                          ("se_det", "Beat detection sensitivity"))):
            ys = [res.get(f"{t}{lv}", {}).get(key) for lv in LEVELS[::-1]] + [res.get("clean", {}).get(key)]
            ax[k].plot(xs, ys, "o-", color=col, label={"em": "electrode motion", "ma": "muscle"}[t])
            ax[k].set_title(title, fontsize=11)
    for a in ax:
        a.set_xticks(xs)
        a.set_xticklabels([str(v) for v in LEVELS[::-1]] + ["clean"])
        a.set_xlabel("SNR (dB)")
        a.grid(alpha=0.3)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    ap.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    ap.add_argument("--work", default=os.path.join(C.DATA, "sqi_check"))
    a = ap.parse_args()
    recs_ids = [9003, 9004] if a.smoke else C.DS2
    model = offsets = None
    if not a.smoke:
        ev = importlib.import_module("06_evaluate")
        model = ev.Model(a.tflite)
        opath = os.path.join(C.RESULTS, "offsets.json")
        offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    recs = []
    for rec in recs_ids:
        log = os.path.join(a.work, f"sim_{rec}_noise.txt")
        truth = os.path.join(a.work, f"{rec}_noise", "truth.npz")
        if not os.path.exists(log):
            raise SystemExit(f"{log} missing: run 15_sqi_check.py{' --smoke' if a.smoke else ''} first")
        recs.append(sq.Rec(f"{rec}_noise", log, truth, model, offsets, a.data_dir, rec, a.smoke))
    res = collect(recs, dict(sq.DEFAULT))
    print(f"DS2 with noise ({len(recs)} records), gate settings {sq.DEFAULT}")
    show(res)
    json.dump(res, open(os.path.join(C.RESULTS, "snr_check.json"), "w"), indent=1)
    print(f"wrote {os.path.join(C.RESULTS, 'snr_check.json')}")
    plot(res, os.path.join(C.RESULTS, "snr_check.png"))


if __name__ == "__main__":
    main()
