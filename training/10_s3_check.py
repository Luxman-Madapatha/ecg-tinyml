#!/usr/bin/env python3
"""Stage 13 (PC check before the board): score the INT8 model on beats cut by the S3's own C code.

The hub firmware (stream_fw) filters the ECG, finds R-peaks, cuts each beat and computes the 4 RR features
in plain C. test/host_stream.c runs exactly that code on the PC and, with --x, prints every beat as an X line:
the exact bytes the model will see on the S3. This script feeds those X lines to model_int8.tflite and scores
them against the true labels (M lines), next to the Python pipeline's score on the same beats. The difference
is the "live gap" before any hardware is involved.

  # all 22 DS2 records: builds host_stream (gcc), exports each record, runs it, scores (about 5-10 min)
  python 10_s3_check.py --records ds2

  # a few records only
  python 10_s3_check.py --records 100 200 232

  # already have logs (from host_stream --x, or a hub serial log with key x on)
  python 10_s3_check.py --logs sim_100.txt hub_log.txt

Writes results/s3_check.json and results/s3_check_beats.csv. Reads results/offsets.json if present.
"""
import argparse
import csv
import importlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np

import common as C

ev = importlib.import_module("06_evaluate")

STREAM = os.path.join(C.ROOT, "stream_fw")
GEN = os.path.join(C.ROOT, "generator")
DSP = os.path.join(C.ROOT, "analog_fw", "components", "ecg_dsp")
EXE = os.path.join(STREAM, "test", "host_stream" + (".exe" if os.name == "nt" else ""))
FS = 360


# ----------------------------------------------------------------------------- running the C code
def build_host():
    if os.path.exists(EXE) and os.path.getmtime(EXE) > max(
            os.path.getmtime(os.path.join(STREAM, "components", "ecg_stream", f)) for f in
            os.listdir(os.path.join(STREAM, "components", "ecg_stream"))) and \
            os.path.getmtime(EXE) > os.path.getmtime(os.path.join(STREAM, "test", "host_stream.c")):
        return EXE
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise SystemExit("no gcc on PATH: install it (Windows: w64devkit or MSYS2 mingw-w64, see the section 1 doc), "
                         f"or build {EXE} by hand (stream_fw/README.md), then rerun")
    ecg = os.path.join(STREAM, "components", "ecg_stream")
    src = [os.path.join(STREAM, "test", "host_stream.c")] + \
          [os.path.join(ecg, f) for f in sorted(os.listdir(ecg)) if f.endswith(".c")] + \
          [os.path.join(DSP, f) for f in ("pan_tompkins.c", "beat_seg.c", "analog_image.c")]
    cmd = [cc, "-std=c11", "-O2", f"-I{ecg}", f"-I{DSP}", f"-I{GEN}", *src, "-lm", "-o", EXE]
    print(f"building host_stream with {cc} ({len(src)} C files) ...")
    subprocess.run(cmd, check=True)
    return EXE


def run_record(rec, work, data_dir, extra):
    out = os.path.join(work, str(rec))
    img = os.path.join(out, "ecg_record.bin")
    if not os.path.exists(img):
        subprocess.run([sys.executable, os.path.join(GEN, "export_analog.py"), "--record", str(rec),
                        "--data-dir", data_dir, "--out", out], check=True, stdout=subprocess.DEVNULL)
    log = os.path.join(work, f"sim_{rec}.txt")
    with open(log, "w") as f:
        subprocess.run([build_host(), "--image", img, "--x", *extra], check=True, stdout=f)
    return log


# ----------------------------------------------------------------------------- reading a log
def parse(path):
    """X lines (model inputs), M lines (truth), record number. One record per log."""
    rec, xs, ms = None, [], []
    for line in open(path, errors="replace"):
        line = line.strip()
        if "|" in line[:24]:  # serial_log.py lines: "<pc_time>|<device line>"
            line = line.split("|", 1)[1]
        p = line.split(",")
        if p[0] == "X" and len(p) >= 8 and len(p[7]) == 2 * C.N_SAMPLES:
            beat = np.frombuffer(bytes.fromhex(p[7]), np.uint8).view(np.int8)
            xs.append((int(p[1]), int(p[2]), [float(v) for v in p[3:7]], beat))
        elif p[0] == "M" and len(p) >= 3:
            ms.append((int(p[1]), C.LABELS.index(p[2])))
        elif p[0] == "S" and len(p) >= 3:
            if ms and int(p[1]) <= ms[-1][0]:  # record restarted (node reset / loop): first pass only
                print(f"  note: {os.path.basename(path)}: record restarted after {len(ms)} beats; first pass only")
                break
            if rec is not None and ms and int(p[2]) != rec:  # node record library: another patient
                print(f"  note: {os.path.basename(path)}: switches to record {p[2]} after {len(ms)} beats of {rec}; "
                      "first record only (split the log: stream_fw/tools/split_log.py)")
                break
            rec = int(p[2])
        elif p[0].startswith("EVT") and len(p) > 2 and p[1] == "host_stream":
            rec = int(p[2].split("=")[1])
    return rec, xs, ms


def match(xn, mn, tol):
    """One-to-one: each detected beat to the true beat within tol samples, after removing the constant delay."""
    if not len(xn) or not len(mn):
        return np.full(len(xn), -1)
    j = np.clip(np.searchsorted(mn, xn), 1, len(mn) - 1)
    near = np.where(np.abs(mn[j] - xn) < np.abs(mn[j - 1] - xn), mn[j], mn[j - 1])
    d = near - xn
    delay = int(np.median(d[np.abs(d) < FS // 2])) if np.any(np.abs(d) < FS // 2) else 0
    out, used = np.full(len(xn), -1), set()
    for i, x in enumerate(xn + delay):
        k = int(np.searchsorted(mn, x))
        best = None
        for c in (k - 1, k, k + 1):
            if 0 <= c < len(mn) and c not in used and abs(mn[c] - x) <= tol and \
                    (best is None or abs(mn[c] - x) < abs(mn[best] - x)):
                best = c
        if best is not None:
            used.add(best)
            out[i] = best
    return out


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", nargs="*", default=[], help="MIT-BIH records, or 'ds2' / 'val'")
    p.add_argument("--logs", nargs="*", default=[], help="existing logs with X and M lines")
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--work", default=os.path.join(C.DATA, "s3_check"))
    p.add_argument("--warmup-s", type=float, default=10, help="skip beats before this (filter + detector settling)")
    p.add_argument("--tol-ms", type=float, default=150)
    p.add_argument("--host-args", default="", help="extra host_stream options, e.g. \"--loss 0.05\"")
    a = p.parse_args()

    recs = []
    for r in a.records:
        recs += C.DS2 if r == "ds2" else C.config()["val_records"] if r == "val" else [int(r)]
    os.makedirs(a.work, exist_ok=True)
    logs = list(a.logs) + [run_record(r, a.work, a.data_dir, a.host_args.split()) for r in recs]
    if not logs:
        raise SystemExit("give --records or --logs")

    m = ev.Model(a.tflite)
    opath = os.path.join(C.RESULTS, "offsets.json")
    offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    ds = C.load_dataset()

    y_s3, p_s3, y_py, p_py, rows, drift_rr, drift_beat, missed, extra = [], [], [], [], [], [], [], 0, 0
    for log in logs:
        rec, xs, ms = parse(log)
        if not xs:
            print(f"{log}: no X lines (run host_stream with --x, or press x on the hub)")
            continue
        xn = np.array([x[0] for x in xs])
        mn = np.array([mm[0] for mm in ms])
        lab = np.array([mm[1] for mm in ms])
        k = match(xn, mn, int(a.tol_ms * FS / 1000))
        keep = (k >= 0) & (xn >= a.warmup_s * FS)
        missed += int(np.sum(mn >= a.warmup_s * FS) - keep.sum())
        extra += int(np.sum((k < 0) & (xn >= a.warmup_s * FS)))
        idx = np.where(keep)[0]

        # the model on the S3's bytes
        inp = {"beat": np.stack([(xs[i][3].astype(np.float32) + 128) / 255.0 for i in idx])[..., None],
               "rr": np.array([xs[i][2] for i in idx], np.float32)}
        pred = ev.decide(m.proba(inp), offsets)
        y = lab[k[idx]]
        y_s3 += list(y)
        p_s3 += list(pred)

        # the Python pipeline on the same true beats. dataset.npz knows a beat by beat_idx = its index among the
        # record's beat annotations; annotations.csv (written with the image) maps sample position -> that index.
        # Without it, count M lines (only right when no M line was lost: no radio loss, log from the start).
        sel = np.where(ds["record"] == rec)[0] if rec is not None else np.array([], int)
        bi = {int(b): j for j, b in zip(sel, ds["beat_idx"][sel])}
        ann = os.path.join(a.work, str(rec), "annotations.csv")
        if os.path.exists(ann):
            mark_of = {int(r["sample"]): int(r["mark"]) for r in csv.DictReader(open(ann))}
            bidx = np.array([mark_of.get(int(v), -1) for v in mn])
        else:
            bidx = np.arange(len(mn))
        both = [(i, bi[int(bidx[k[i]])]) for i in idx if int(bidx[k[i]]) in bi]
        if both:
            jj = np.array([j for _, j in both])
            dsub = {key: v[jj] for key, v in ds.items() if getattr(v, "shape", ())[:1] == ds["y"].shape[:1]}
            pin = C.inputs(dsub)
            y_py += list(dsub["y"])
            p_py += list(ev.decide(m.proba(pin), offsets))
            # how far the S3's inputs are from the training inputs for the same beats
            s3_rr = np.array([xs[i][2] for i, _ in both])
            drift_rr.append(np.abs(s3_rr - dsub["rr"]).mean(0))
            s3_b = np.stack([(xs[i][3].astype(np.float32) + 128) / 255.0 for i, _ in both])
            tr_b = dsub["X"].reshape(len(jj), -1)
            drift_beat += [np.corrcoef(u, v)[0, 1] for u, v in zip(s3_b, tr_b) if u.std() > 0 and v.std() > 0]
            if len(np.unique(dsub["y"])) and np.mean(dsub["y"] == lab[k[[i for i, _ in both]]]) < 0.98:
                print(f"  warning: record {rec}: labels disagree between the image and dataset.npz "
                      "(beat order differs?) - the Python column for it is unreliable")
        for n_, i in zip(pred, idx):
            rows.append({"record": rec, "n": xs[i][0], "true": C.LABELS[lab[k[i]]], "s3": C.LABELS[n_],
                         "pre_s": xs[i][2][0], "post_s": xs[i][2][1]})
        print(f"{os.path.basename(log)}: record {rec}, {len(idx)} beats scored, "
              f"{len(both)} also in dataset.npz")

    s3 = C.scores(np.array(y_s3), np.array(p_s3))
    C.print_scores("S3 path (C beat cutting + RR features, INT8 model)", s3)
    out = {"model": os.path.basename(a.tflite), "logs": [os.path.basename(x) for x in logs], "s3": s3,
           "missed_beats": missed, "extra_detections": extra, "offsets": offsets, "date": C.now()}
    if y_py:
        py = C.scores(np.array(y_py), np.array(p_py))
        C.print_scores("Python path (training beats, same records and beats)", py)
        gap = s3["macro_f1"] - py["macro_f1"]
        gap_nsv = s3["nsv_f1"] - py["nsv_f1"]
        rr_d = np.mean(drift_rr, 0)
        out.update(python=py, gap_macro=gap, gap_nsv=gap_nsv, rr_mean_abs_diff=rr_d.tolist(),
                   beat_corr_median=float(np.median(drift_beat)) if drift_beat else None)
        print(f"\nlive gap (S3 - Python): macro-F1 {gap * 100:+.1f} points, mean F1 N/S/V {gap_nsv * 100:+.1f} points")
        print("input drift: RR features mean |diff| = " + ", ".join(f"{v:.3f}" for v in rr_d) +
              f"   beat shape correlation median = {out['beat_corr_median']:.3f}")
        verdict = ("OK: under 2 points, go to the board" if gap > -0.02 else
                   "GAP: over 2 points - see 'If the PC check shows a gap' in the section 1 doc")
        print(verdict)
        out["verdict"] = verdict
    print(f"detection: {missed} true beats missed, {extra} extra detections (after the {a.warmup_s:.0f} s warm-up)")
    json.dump(out, open(os.path.join(C.RESULTS, "s3_check.json"), "w"), indent=1)
    with open(os.path.join(C.RESULTS, "s3_check_beats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["record"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.join(C.RESULTS, 's3_check.json')} and s3_check_beats.csv")


if __name__ == "__main__":
    main()
