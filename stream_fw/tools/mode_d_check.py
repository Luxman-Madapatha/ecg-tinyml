#!/usr/bin/env python3
"""Score a Mode D run from the S3 hub's log (or the host test's output).

  python mode_d_check.py --log pass_hub_log.txt [--figs figs] [--warmup-s 10] [--tol-ms 150]

Reads the hub lines:
  M,n,label        true beat (from the node's frames)     R,n,amp,sb       detection
  C,n,pred,conf,rr classified beat ('-' = no classifier)  G,n,len,action   gap (interp | reset)
  S,n,record       record (re)start                       STAT,...         link and processing counters
  B,seq,n,len,rr,hex  beat samples (key b on the hub)

Detection is scored like Mode C (ANSI/AAMI EC57: one-to-one matching within +/-150 ms after removing the
constant filter delay), on the signal the hub actually received: the first --warmup-s seconds, and
--settle-s seconds after every detector reset, are left out. Lost signal is reported separately.
PASS: sensitivity > 99 %.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

FS = 360
LBL = "NSVFQ"
LINE = re.compile(r"(?:^|\|)\s*(S|M|R|C|G|B|N|STAT|EVT),(.*)$")
STAT_FIELDS = ["t_s", "frames", "dup", "late", "retx", "nacks", "gaps_interp", "gaps_reset", "samples_lost",
               "samples", "dets", "beats", "classified", "qdrop"]


def parse(path):
    d = {k: [] for k in "SMRCGBN"}
    stat = None
    for raw in open(path, encoding="utf-8", errors="replace"):
        m = LINE.search(raw.strip())
        if not m:
            continue
        kind, rest = m.group(1), m.group(2).split(",")
        try:
            if kind == "S":
                rec_here = int(rest[1]) if len(rest) > 1 and rest[1].strip().isdigit() else None
                if d.get("rec") is not None and rec_here is not None and rec_here != d["rec"]:
                    print(f"note: the log switches to record {rec_here} after {len(d['M'])} beats of record "
                          f"{d['rec']}; scoring the first record only (split it: tools/split_log.py)")
                    break
                if rec_here is not None:
                    d["rec"] = rec_here
                if d["M"] and int(rest[0]) <= d["M"][-1][0]:
                    # the record started again with sample numbers from the start (node reset, key r on the
                    # node, or the record looped): the numbers would repeat, so score the first pass only
                    print(f"note: record restarted at sample {int(rest[0])} after {len(d['M'])} beats; "
                          "scoring the first pass only")
                    break
                d["S"].append(int(rest[0]))
            elif kind == "M":
                d["M"].append((int(rest[0]), LBL.index(rest[1][0])))
            elif kind == "R":
                d["R"].append(int(rest[0]))
            elif kind == "C":
                d["C"].append((int(rest[0]), rest[1][0], float(rest[2])))
            elif kind == "G":
                d["G"].append((int(rest[0]), int(rest[1]), rest[2].strip()))
            elif kind == "B":
                d["B"].append((int(rest[1]), int(rest[2]), int(rest[3]), rest[4].strip()))
            elif kind == "N":
                d["N"].append((int(rest[0]), int(rest[1])))
            elif kind == "STAT" and len(rest) >= len(STAT_FIELDS):
                stat = dict(zip(STAT_FIELDS, map(float, rest[:len(STAT_FIELDS)])))
        except (ValueError, IndexError):
            continue
    return d, stat


def excluded(n, zones):
    return any(a <= n < b for a, b in zones)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", required=True)
    p.add_argument("--warmup-s", type=float, default=10.0)
    p.add_argument("--settle-s", type=float, default=3.0, help="left out after each detector reset")
    p.add_argument("--tol-ms", type=float, default=150.0)
    p.add_argument("--figs", help="save charts here")
    p.add_argument("--out", default="mode_d_summary.txt")
    a = p.parse_args()

    d, stat = parse(a.log)
    if not d["M"]:
        sys.exit("no M lines: is this the hub log, with the node streaming?")
    marks = np.array(d["M"], dtype=np.int64).reshape(-1, 2)
    dets = np.array(sorted(set(d["R"])), dtype=np.int64)
    start = min([marks[0, 0]] + d["S"][:1])
    zones = [(start, start + int(a.warmup_s * FS))]
    for n, ln, act in d["G"]:
        if act == "reset":
            zones.append((n, n + ln + int(a.settle_s * FS)))
        else:  # interpolated: no real signal there
            zones.append((n - int(0.15 * FS), n + ln + int(0.15 * FS)))
    keep_m = np.array([not excluded(n, zones) for n in marks[:, 0]], bool)
    keep_d = np.array([not excluded(n, zones) for n in dets], bool)
    M, L, R = marks[keep_m, 0], marks[keep_m, 1], dets[keep_d]
    tol = int(round(a.tol_ms / 1000 * FS))

    # constant delay (filter + detector), removed before matching
    if len(R) and len(M):
        j = np.clip(np.searchsorted(M, R), 1, len(M) - 1)
        near = np.where(np.abs(R - M[j - 1]) < np.abs(R - M[j]), M[j - 1], M[j])
        off = R - near
        off = off[np.abs(off) <= tol]
        delay = int(np.median(off)) if len(off) else 0
    else:
        delay = 0
    Rs = R - delay

    # one-to-one matching, closest pairs first
    pairs = []
    for i, r in enumerate(Rs):
        k = np.searchsorted(M, r)
        for kk in (k - 1, k, k + 1):
            if 0 <= kk < len(M) and abs(int(M[kk]) - int(r)) <= tol:
                pairs.append((abs(int(M[kk]) - int(r)), i, kk))
    pairs.sort()
    used_r, used_m, match = set(), set(), {}
    for dist, i, kk in pairs:
        if i in used_r or kk in used_m:
            continue
        used_r.add(i)
        used_m.add(kk)
        match[kk] = i
    tp = len(match)
    fn = len(M) - tp
    fp = len(Rs) - tp
    se = 100.0 * tp / max(1, tp + fn)
    pp = 100.0 * tp / max(1, tp + fp)
    err_ms = np.array([(Rs[i] - M[k]) * 1000.0 / FS for k, i in match.items()])

    lines = []
    out = lines.append
    span_min = (marks[-1, 0] - start) / FS / 60
    out(f"signal            : {span_min:.1f} min of stream, {len(d['S'])} record start(s); "
        f"{a.warmup_s:.0f} s warm-up and {a.settle_s:.0f} s after each reset left out")
    if stat:
        lost_pct = 100.0 * stat["samples_lost"] / max(1, stat["samples_lost"] + stat["samples"] - 0)
        out(f"link              : {stat['frames']:.0f} frames received, {stat['retx']:.0f} of them resends, "
            f"{stat['dup']:.0f} duplicates, {stat['late']:.0f} too late; {stat['nacks']:.0f} resend requests")
        out(f"signal lost       : {stat['samples_lost']:.0f} samples ({lost_pct:.2f} %) in "
            f"{stat['gaps_interp']:.0f} interpolated + {stat['gaps_reset']:.0f} reset gaps")
    out(f"true beats scored : {len(M)} (of {len(marks)} received)   detections: {len(Rs)}")
    out(f"filter delay      : {delay * 1000.0 / FS:+.1f} ms (removed before matching)")
    out(f"TP / FN / FP      : {tp} / {fn} / {fp}   (match window +/-{a.tol_ms:.0f} ms)")
    out(f"sensitivity Se    : {se:.2f} %")
    out(f"pos. predictivity : {pp:.2f} %")
    if len(err_ms):
        out(f"timing error      : median {np.median(err_ms):.1f} ms, p95 {np.percentile(np.abs(err_ms), 95):.1f} ms")
    per_class = {}
    for c in range(5):
        idx = np.where(L == c)[0]
        if len(idx):
            hit = sum(1 for k in idx if k in match)
            per_class[c] = 100.0 * hit / len(idx)
            out(f"  class {LBL[c]}         : Se {per_class[c]:.2f} %  ({hit}/{len(idx)})")

    # classification: C lines sit on detections; their true label comes from the matched mark
    det_index = {int(r): i for i, r in enumerate(R)}
    inv = {i: k for k, i in match.items()}
    conf = np.zeros((5, 5), int)
    n_cls = 0
    for n, pred, _ in d["C"]:
        if pred == "-" or n not in det_index:
            continue
        i = det_index[n]
        if i in inv:
            conf[L[inv[i]], LBL.index(pred)] += 1
            n_cls += 1
    if n_cls:
        acc = 100.0 * np.trace(conf) / n_cls
        out(f"classification    : {n_cls} matched beats classified, accuracy {acc:.2f} %")
        out("  confusion (rows true N S V F Q, columns predicted):")
        for c in range(5):
            out("    " + LBL[c] + "  " + " ".join(f"{v:6d}" for v in conf[c]))
    else:
        out("classification    : none (no classifier on the hub yet: C lines show '-')")

    # beats with true labels, in the BeatSet layout (if B lines were on)
    if d["B"]:
        rows = []
        for seq, n, nvalid, rr, hx in d["B"]:
            if n in det_index and det_index[n] in inv and len(hx) == 374:
                v = (np.frombuffer(bytes.fromhex(hx), np.int8).astype(np.float32) + 128) / 255.0
                rows.append((v, L[inv[det_index[n]]], n, rr))
        if rows:
            np.savez_compressed("stream_beats.npz", samples=np.stack([r[0] for r in rows]),
                                label=np.array([r[1] for r in rows], np.uint8), record=np.zeros(len(rows), np.uint16),
                                beat_idx=np.array([r[2] for r in rows], np.uint32),
                                rr_prev_ms=np.array([r[3] for r in rows], np.float32))
            out(f"beats saved       : {len(rows)} labelled beats -> stream_beats.npz")

    ok = se > 99.0
    out(f"result            : {'PASS' if ok else 'FAIL'}  (Se > 99 % required)")
    text = "\n".join(lines)
    print(text)
    with open(a.out, "w") as f:
        f.write(text + "\n")

    if a.figs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(a.figs, exist_ok=True)
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.6]})
        if len(err_ms):
            ax[0].hist(err_ms, bins=np.arange(-40, 41, 2.78), color="#0F8B8D")
        ax[0].set_title(f"R-peak timing error ({delay * 1000 / FS:+.0f} ms delay removed)", loc="left")
        ax[0].set_xlabel("ms")
        names = [LBL[c] for c in per_class]
        ax[1].bar(names, list(per_class.values()), color="#0F8B8D")
        ax[1].axhline(99, color="#E4572E", ls="--", lw=1)
        ax[1].set_ylim(min(90, min(per_class.values(), default=100) - 1), 100.5)
        ax[1].set_title("Detection sensitivity per class (dashed = 99 %)", loc="left")
        t_end = (marks[-1, 0] - start) / FS / 60
        for n, ln, act in d["G"]:
            x = (n - start) / FS / 60
            ax[2].bar(x, ln / FS, width=max(t_end / 400, ln / FS / 60), color="#E4572E" if act == "reset" else "#F2A541")
        ax[2].set_xlim(0, t_end)
        ax[2].set_xlabel("minutes")
        ax[2].set_ylabel("signal lost (s)")
        ax[2].set_title("Gaps: orange = interpolated, red = detector reset", loc="left")
        for x in ax:
            x.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = os.path.join(a.figs, "11_mode_d_link_detection.png")
        fig.savefig(path, dpi=150)
        print(f"chart: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
