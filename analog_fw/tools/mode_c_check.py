#!/usr/bin/env python3
"""Mode C pass check: R-peak detection sensitivity through the analog chain, plus labelled beats.

  python mode_c_check.py --log hub_log.txt --annotations ..\\..\\generator\\analog_image\\annotations.csv --figs figs
  python mode_c_check.py --log sim\\truth_log.txt sim\\detector_log.txt --annotations ...     (simulated run)

Ground truth = the M lines: the S3 logs the C5's R-MARK pulse for every annotated beat on its own
sample clock, and an S line (SYNC) at the start of every playback. Each detection (R line) is matched to
the nearest unmatched mark within +/-150 ms, after removing the chain's constant delay (median offset).

Reports sensitivity Se = TP/(TP+FN) and positive predictivity +P = TP/(TP+FP), overall and per class,
and PASS if Se > 99 %. Beats the S3 cut (B lines) are matched the same way, given the true label of their
annotation, and saved as analog_beats.npz in the same layout as the generator's BeatSet (so they can be
classified, replayed with ecg_gen.py --npz, or compared with the digital pipeline).
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "..", "generator")
LABELS = "NSVFQ"
FS = 360


def read_lines(paths):
    out = {"S": [], "M": [], "R": [], "B": [], "A": [], "LO": []}
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                raw = raw.strip()
                line = raw.partition("|")[2] if "|" in raw[:20] else raw
                parts = line.split(",")
                k = parts[0]
                if k not in out:
                    continue
                try:
                    if k in ("S", "M"):
                        out[k].append(int(parts[1]))
                    elif k == "R":
                        out[k].append((int(parts[1]), float(parts[2]), parts[3] == "1"))
                    elif k == "A":
                        out[k].append((int(parts[1]), int(parts[2])))
                    elif k == "LO":
                        out[k].append((int(parts[1]), int(parts[2]), int(parts[3])))
                    elif k == "B" and len(parts) == 6 and len(parts[5]) == 374:
                        out[k].append((int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]),
                                       np.frombuffer(bytes.fromhex(parts[5]), np.int8)))
                except ValueError:
                    pass  # a garbled serial line
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", nargs="+", required=True, help="S3 log(s): serial_log.py output, or simulated logs")
    p.add_argument("--annotations", required=True, help="annotations.csv from export_analog.py")
    p.add_argument("--tol-ms", type=float, default=150.0, help="match window (ANSI/AAMI EC57 uses 150 ms)")
    p.add_argument("--record", type=int, default=0, help="record number stored with the beats")
    p.add_argument("--warmup-s", type=float, default=10.0,
                   help="seconds after each playback start left out of the score (coupling capacitors settle, detector learns)")
    p.add_argument("--npz", default="analog_beats.npz")
    p.add_argument("--figs", help="folder for charts")
    p.add_argument("--out", default="mode_c_summary.txt")
    a = p.parse_args()

    with open(a.annotations, newline="") as f:
        ann = list(csv.DictReader(f))
    d = read_lines(a.log)
    marks = np.array(sorted(d["M"]))
    if len(marks) == 0:
        sys.exit("no M lines: is the R-MARK wire (C5 GPIO24 -> S3 GPIO6) connected?")
    syncs = sorted(d["S"]) or [int(marks[0]) - 1]
    # ordinal of each mark within its playback = index into annotations.csv
    ordinal = np.zeros(len(marks), int)
    for i, m in enumerate(marks):
        start = max([s for s in syncs if s <= m], default=syncs[0])
        ordinal[i] = np.sum((marks >= start) & (marks < m))
    labels = np.array([LABELS.index(ann[o]["label"]) if o < len(ann) else 4 for o in ordinal])

    # leave out the warm-up after each playback start
    warm = int(a.warmup_s * FS)
    def in_warmup(i):
        start = max([s for s in syncs if s <= i], default=None)
        return start is not None and i - start < warm
    keep_m = np.array([not in_warmup(m) for m in marks])
    marks, ordinal, labels = marks[keep_m], ordinal[keep_m], labels[keep_m]
    dets = [x for x in sorted(d["R"]) if not in_warmup(x[0])]
    r_idx = np.array([r for r, _, _ in dets])
    tol = int(round(a.tol_ms * FS / 1000))
    # constant delay of the analog chain + detector: median offset to the nearest mark
    near = [m - r for r in r_idx for m in [marks[np.argmin(np.abs(marks - r))]] if abs(m - r) <= 90]
    delay = int(np.median(near)) if near else 0
    # greedy one-to-one matching, in time order
    used = np.zeros(len(marks), bool)
    det_mark = np.full(len(r_idx), -1)
    j0 = 0
    for i, r in enumerate(r_idx):
        t = r + delay
        while j0 < len(marks) and marks[j0] < t - tol:
            j0 += 1
        best, bd = -1, tol + 1
        j = j0
        while j < len(marks) and marks[j] <= t + tol:
            if not used[j] and abs(marks[j] - t) < bd:
                best, bd = j, abs(marks[j] - t)
            j += 1
        if best >= 0:
            used[best] = True
            det_mark[i] = best
    tp = int(used.sum())
    fn = len(marks) - tp
    fp = int((det_mark < 0).sum())
    se = 100 * tp / max(tp + fn, 1)
    ppv = 100 * tp / max(tp + fp, 1)
    err = (r_idx[det_mark >= 0] + delay - marks[det_mark[det_mark >= 0]]) * 1000 / FS

    rep = []
    rep.append(f"duration          : {(marks[-1] - marks[0]) / FS / 60:.1f} min scored, {len(syncs)} playback start(s), "
               f"first {a.warmup_s:g} s after each left out")
    rep.append(f"annotated beats   : {len(marks)}   detections: {len(r_idx)}   search-back: {sum(sb for _, _, sb in dets)}")
    rep.append(f"chain delay       : {delay * 1000 / FS:+.1f} ms (detection relative to the R-MARK, removed before matching)")
    rep.append(f"TP / FN / FP      : {tp} / {fn} / {fp}   (match window +/-{a.tol_ms:.0f} ms)")
    rep.append(f"sensitivity Se    : {se:.2f} %")
    rep.append(f"pos. predictivity : {ppv:.2f} %")
    if len(err):
        rep.append(f"timing error      : median {np.median(np.abs(err)):.1f} ms, p95 {np.percentile(np.abs(err), 95):.1f} ms")
    for c in range(5):
        m = labels == c
        if m.any():
            rep.append(f"  class {LABELS[c]}         : Se {100 * used[m].mean():6.2f} %  ({int(used[m].sum())}/{int(m.sum())})")
    missed = marks[~used][:10]
    if len(missed):
        rep.append(f"first missed marks: {[int(x) for x in missed]} (sample index; first annotation ordinals {[int(ordinal[i]) for i in np.flatnonzero(~used)[:10]]})")
    if d["LO"]:
        rep.append(f"lead-off events   : {len(d['LO'])} (check the RA/LA/RL connections if any during the run)")

    # beats cut on the S3 -> labelled BeatSet
    beats = []
    det_by_r = {int(r): k for k, r in enumerate(r_idx)}
    for seq, r, n_valid, rr_ms, q in d["B"]:
        k = det_by_r.get(r, -1)
        if k >= 0 and det_mark[k] >= 0:
            mk = det_mark[k]
            beats.append((int(ordinal[mk]), int(labels[mk]), rr_ms, n_valid, (q.astype(np.float32) + 128) / 255))
    if beats:
        z = dict(record=np.full(len(beats), a.record, np.uint16), beat_idx=np.array([b[0] for b in beats], np.uint32),
                 label=np.array([b[1] for b in beats], np.uint8), rr_prev_ms=np.array([b[2] for b in beats], np.float32),
                 rr_next_ms=np.zeros(len(beats), np.float32), n_valid=np.array([b[3] for b in beats], np.uint8),
                 samples=np.stack([b[4] for b in beats]).astype(np.float32))
        for i, v in enumerate(z["n_valid"]):
            z["samples"][i, v:] = 0.0
        np.savez_compressed(a.npz, **z)
        rep.append(f"beats saved       : {len(beats)} labelled beats -> {a.npz} "
                   f"(N/S/V/F/Q {'/'.join(map(str, np.bincount(z['label'], minlength=5)))})")

    passed = se > 99.0
    rep.append(f"result            : {'PASS' if passed else 'FAIL'}  (Se > 99 % required)")
    print("\n".join(rep))
    with open(a.out, "w") as f:
        f.write("\n".join(rep) + "\n")

    if a.figs:
        sys.path.insert(0, GEN)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import viz
        os.makedirs(a.figs, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
        ax[0].hist(err, bins=40, color=viz.ACCENT, edgecolor="white")
        ax[0].set_title(f"Detection timing error after removing {delay * 1000 / FS:.0f} ms delay")
        ax[0].set_xlabel("ms")
        se_c = [100 * used[labels == c].mean() if (labels == c).any() else np.nan for c in range(5)]
        ax[1].bar(list(LABELS), se_c, color=[viz.CLASS_COLORS[c] for c in LABELS])
        ax[1].axhline(99, color=viz.CRITICAL, ls="--", lw=1)
        ax[1].set_ylim(min(90, np.nanmin(se_c) - 2), 100.5)
        ax[1].set_title("Detection sensitivity per class (dashed = 99 % pass line)")
        fig.tight_layout()
        print("chart:", viz.save_or_show(fig, "8_mode_c_detection", a.figs))
        if d["A"]:
            A = np.array(d["A"])
            i0 = A[0, 0]
            sel = A[:, 0] < i0 + 10 * FS
            fig, ax = plt.subplots(figsize=(12, 3.4))
            ax.plot((A[sel, 0] - i0) / FS, A[sel, 1], color="#191919", lw=0.9, label="S3 ADC (AD8232 output)")
            for r in r_idx[(r_idx >= i0) & (r_idx < i0 + 10 * FS)]:
                ax.axvline((r - i0) / FS, color=viz.ACCENT, lw=1)
            for m in marks[(marks >= i0) & (marks < i0 + 10 * FS)]:
                ax.axvline((m - delay - i0) / FS, color=viz.SECOND, lw=1, ls=":")
            ax.set_title("10 s of the captured signal: blue = detections, orange dotted = R-MARK (delay removed)")
            ax.set_xlabel("s")
            ax.set_ylabel("ADC code")
            fig.tight_layout()
            print("chart:", viz.save_or_show(fig, "9_mode_c_signal", a.figs))
        if beats:
            import sources as S
            bset = S.BeatSet(**z)
            print("chart:", viz.save_or_show(viz.plot_beats(bset, per_class=20, title="Beats cut on the S3 from the analog chain"),
                                             "10_mode_c_beats", a.figs))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
