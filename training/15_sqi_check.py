#!/usr/bin/env python3
"""Section 3, feature 4: signal quality. Is the ECG good enough to trust the beats and alerts made from it?

The hub (stream_fw/components/ecg_stream/sqi.c) checks every 1 s block for lead-off, flat line, clipping,
noise (high-frequency energy against the QRS amplitude), artefact (peak-to-peak against the QRS amplitude) and
odd beats (beats that match none of the recent beat shapes). Beats in bad signal get a '~' flag and do not
count for the rhythm monitor or the alerts; a long RR that spans bad signal is not reported as a pause.

Test data: real MIT-BIH records with real noise mixed in. The MIT-BIH Noise Stress Test Database (NSTDB,
PhysioNet) has 30 min each of electrode-motion noise (em), muscle noise (ma) and baseline wander (bw) recorded
from people. Each record gets: 5 min clean, then 60 s corrupted / 60 s clean in turn, the corruption cycling
through (order rotated per record):

  bad (should be flagged)          em and ma at 6 and 0 dB SNR, flat line 60 s, lead-off (rail) 60 s, clipping (gain x4)
  mild (should NOT be flagged)     em and ma at 18 dB
  grey (not scored)                em and ma at 12 dB, bw at 0 dB (the 0.5 Hz filter removes most of it)

SNR as in the NSTDB: signal power = (median QRS peak-to-peak)^2 / 8. DS1 records take noise from the first
half of each NSTDB record and DS2 records from the second half, so tuning and test never share noise.
Clean records (no noise added) are scored too: the share of their time flagged is monitoring time lost.
Stretches the MIT-BIH annotators marked noisy ('~' annotations on the lead used) are reported apart.

  python 15_sqi_check.py --tune           # thresholds on DS1 (+ noise), then score DS2 once
  python 15_sqi_check.py                  # score DS2 with the C defaults (sqi.c sq_default_config)
  python 15_sqi_check.py --verify 100     # C decisions == this script's decisions (record 100 with noise)
  python 15_sqi_check.py --smoke          # synthetic ECG + synthetic noise, no wfdb / TensorFlow (pipeline test)

Needs: wfdb, the MIT-BIH records in data/mitdb (as before) and NSTDB em / ma / bw (downloaded to data/nstdb
on the first run, about 12 MB). Writes results/sqi_check.json.
"""
import argparse
import collections
import csv
import importlib
import itertools
import json
import os
import subprocess
import sys
import time
import zlib

import numpy as np

import common as C

s3 = importlib.import_module("10_s3_check")
import export_analog as EA  # noqa: E402  (generator/, on the path via common)
import sources as S  # noqa: E402

FS = 360
BLK = 360
CPM = 600.0
SLOT = 60          # s
CLEAN_START = 300  # s of clean signal first
TYPES = ["em6", "ma6", "flat", "em18", "em0", "leadoff", "ma12", "ma0", "clip", "ma18", "em12", "bw0"]
BAD = ["em6", "em0", "ma6", "ma0", "flat", "leadoff", "clip"]
MILD = ["em18", "ma18"]
GREY = ["em12", "ma12", "bw0"]
AFTER_S = 5        # s after a corrupted slot not scored (the hold and the beat templates settle)
WARMUP_S = 10
# C defaults (sqi.c sq_default_config): flat_mv, hf_ratio, pp_ratio, corr_min, bad_beats, hold, clip_n
DEFAULT = dict(flat=0.04, hf=0.2, pp=99.0, corr=0.7, beats=2, hold=2, clip=10)
GRID = dict(hf=[0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 99], pp=[2.5, 3.0, 4.0, 5.0, 99],
            corr=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -9], beats=[2, 3, 4], clip=[3, 10, 20, 40])  # 99 / -9 = that check off
MAX_FALSE = 1.0    # % of clean time flagged allowed when tuning


# ----------------------------------------------------------------------------- signals
def load_mit(rec, data_dir):
    """Raw MLII (mV), beat annotations, and per-sample 'annotated noisy' for that lead."""
    import warnings

    import wfdb
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    path = os.path.join(data_dir, str(rec))
    r = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    ch = r.sig_name.index("MLII") if "MLII" in r.sig_name else 0
    x = np.nan_to_num(r.p_signal[:, ch])
    noisy = np.zeros(len(x), bool)
    state, t0 = False, 0
    sub = ann.subtype if ann.subtype is not None else np.zeros(len(ann.sample), int)
    for s, sym, st in zip(ann.sample, ann.symbol, sub):
        if sym == "~":  # signal quality change: subtype bit k = signal k noisy, -1 = all unreadable
            noisy[t0:s] = state
            state, t0 = bool(int(st) == -1 or (int(st) >> ch) & 1), int(s)
    noisy[t0:] = state
    return x, np.asarray(ann.sample), list(ann.symbol), noisy


def nstdb(name, d):
    import wfdb
    if not os.path.exists(os.path.join(d, name + ".hea")):
        print(f"downloading NSTDB {name} to {d} ...")
        os.makedirs(d, exist_ok=True)
        wfdb.dl_database("nstdb", d, records=[name])
    return np.nan_to_num(wfdb.rdrecord(os.path.join(d, name)).p_signal[:, 0])


def synth_noise(kind, n, seed):
    """--smoke only: rough stand-ins for the NSTDB noise (NOT the real thing)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    if kind == "ma":  # broadband
        return np.convolve(w, [0.5, 0.3, 0.2], "same")
    if kind == "em":  # slow, in the ECG band
        k = np.exp(-np.arange(60) / 15.0)
        return np.convolve(w, k / k.sum(), "same") * 3
    t = np.arange(n) / FS  # bw
    return np.sin(2 * np.pi * 0.3 * t) + np.cumsum(w) * 0.002


def qrs_pp(x, beats):
    pp = [np.ptp(x[max(0, b - 18):b + 18]) for b in beats if 18 <= b < len(x) - 18]
    return float(np.median(pp)) if pp else 1.0


def src_clipped(x, nb):
    """Blocks where the record itself, at 600 codes per mV, reaches a rail (3+ samples): already clipped before any
    corruption (e.g. record 116, R waves above 3.4 mV). Flagging those is right, so they are not counted as false."""
    base = np.clip(np.round(2048 + (x - np.median(x)) * CPM), 0, 4095)
    rail = (base <= 4) | (base >= 4091)
    return rail[:nb * BLK].reshape(nb, BLK).sum(1) >= 3


def schedule(n_samples, rot):
    """Per 1 s block: corruption type or 'clean'."""
    nb = n_samples // BLK
    lab = np.array(["clean"] * nb, dtype=object)
    order = TYPES[rot % len(TYPES):] + TYPES[:rot % len(TYPES)]
    i = 0
    for k, t0 in enumerate(range(CLEAN_START, nb - SLOT + 1, SLOT)):
        if k % 2 == 0:
            lab[t0:t0 + SLOT] = order[i % len(order)]
            i += 1
    return lab


def build(rec, rot, half, noise, out_dir, src, seed=0):
    """Corrupted image of one record. src = (x, ann_samples, ann_symbols, annotated_noisy)."""
    x, ann_s, ann_sym, annot = src
    lab = schedule(len(x), rot)
    rng = np.random.default_rng(seed * 1000 + rec)
    sig_p = qrs_pp(x, ann_s) ** 2 / 8
    y = x.copy()
    codes_override = {}
    k = 0
    while k < len(lab):
        t = lab[k]
        j = k
        while j < len(lab) and lab[j] == t:
            j += 1
        if t != "clean":
            a, b = k * BLK, j * BLK
            if t[:2] in ("em", "ma", "bw"):
                nz = noise[t[:2]]
                lo, hi = (0, len(nz) // 2) if half == 0 else (len(nz) // 2, len(nz))
                off = int(rng.integers(lo, hi - (b - a)))
                seg = nz[off:off + (b - a)] - nz[off:off + (b - a)].mean()
                snr = float(t[2:])
                y[a:b] += seg * np.sqrt(sig_p / (np.mean(seg ** 2) * 10 ** (snr / 10)))
            else:
                codes_override[(a, b)] = t
        k = j
    codes = np.round(2048 + (y - np.median(x)) * CPM)
    for (a, b), t in codes_override.items():
        if t == "flat":
            codes[a:b] = 2048 + rng.integers(-1, 2, b - a)
        elif t == "leadoff":
            codes[a:b] = 4095
        elif t == "clip":
            codes[a:b] = 2048 + 4 * (codes[a:b] - 2048)
    codes = np.clip(codes, 0, 4095).astype("<u2")
    keep = [(int(s), y_) for s, y_ in zip(ann_s, ann_sym) if y_ in S.AAMI and 0 <= s < len(codes)]
    marks = b"".join(EA.MARK.pack(s, S.AAMI[y_]) for s, y_ in keep)
    payload = codes.tobytes() + marks
    header = EA.HEADER.pack(EA.AI_MAGIC, 1, EA.HEADER.size, FS, rec, len(codes), len(keep), CPM, 2048, 0,
                            zlib.crc32(payload), int(time.time()), 0)
    os.makedirs(out_dir, exist_ok=True)
    img = os.path.join(out_dir, "ecg_record.bin")
    open(img, "wb").write(header + payload)
    with open(os.path.join(out_dir, "annotations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mark", "sample", "symbol", "label"])
        for i, (s, y_) in enumerate(keep):
            w.writerow([i, s, y_, C.LABELS[S.AAMI[y_]]])
    nb = len(codes) // BLK
    annot_b = annot[:nb * BLK].reshape(nb, BLK).any(1) if len(annot) >= nb * BLK else np.zeros(nb, bool)
    np.savez(os.path.join(out_dir, "truth.npz"), lab=lab.astype(str), annot=annot_b, srcclip=src_clipped(x, nb))
    return img


# ----------------------------------------------------------------------------- logs
def run_host(img, log, extra=()):
    with open(log, "w") as f:
        subprocess.run([s3.build_host(), "--image", img, "--x", "--q", *extra], check=True, stdout=f)
    return log


def parse(path):
    q, xs, ms, cs, ws = [], [], [], [], []
    for line in open(path, errors="replace"):
        line = line.strip()
        if "|" in line[:24]:
            line = line.split("|", 1)[1]
        p = line.split(",")
        if p[0] == "Q" and len(p) >= 16:
            q.append((int(p[1]), p[2], int(p[3]), *map(float, p[5:11]), int(p[11]), *map(float, p[12:16])))
        elif p[0] == "X" and len(p) >= 8 and len(p[7]) == 2 * C.N_SAMPLES:
            beat = np.frombuffer(bytes.fromhex(p[7]), np.uint8).view(np.int8)
            xs.append((int(p[1]), [float(v) for v in p[3:7]], beat))
        elif p[0] == "M" and len(p) >= 3:
            ms.append((int(p[1]), C.LABELS.index(p[2])))
        elif p[0] == "C" and len(p) >= 6:
            cs.append((int(p[1]), p[2], float(p[3]), p[5]))
        elif p[0] == "W" and len(p) >= 3:
            ws.append((int(p[1]), p[2]))
        elif p[0] == "EVT" and len(p) > 2 and p[1] == "sq":
            ws.append((-1, "relearns=" + dict(kv.split("=") for kv in p[2:] if "=" in kv).get("relearns", "0")))
    qa = {}
    if q:
        cols = list(zip(*q))
        qa = dict(n=np.array(cols[0]), raw=np.array(cols[1]), bad=np.array(cols[2], bool),
                  pp_raw=np.array(cols[3]), ypp=np.array(cols[4]), hf=np.array(cols[5]), qrs=np.array(cols[6]),
                  hf_r=np.array(cols[7]), pp_r=np.array(cols[8]), rail=np.array(cols[9]),
                  corr=np.stack([np.array(cols[10 + i]) for i in range(4)], 1))
        qa["L"] = np.array(["L" in r for r in qa["raw"]])  # lead-off: fixed limits (and the node flag), from the C
    return qa, xs, ms, cs, ws


# ----------------------------------------------------------------------------- the C decisions, in Python
def decide(q, p):
    """Port of sqi.c decide(): per block, the raw flags and the bad state (with the hold)."""
    L = q["L"]
    Cl = ~L & (q["rail"] >= p["clip"])
    n = q["n"]
    prev_ok = np.r_[False, n[1:] - n[:-1] == BLK]
    flat_now = q["pp_raw"] < p["flat"]
    F = flat_now & prev_ok & np.r_[False, flat_now[:-1]]
    N = q["hf_r"] > p["hf"]
    A = q["pp_r"] > p["pp"]
    c = q["corr"]
    B = ((c >= -0.5) & (c < p["corr"])).sum(1) >= p["beats"]
    raw = L | Cl | F | N | A | B
    bad = raw.copy()
    for s in range(1, p["hold"]):
        ok = np.r_[np.zeros(s, bool), n[s:] - n[:-s] == s * BLK]
        bad |= ok & np.r_[np.zeros(s, bool), raw[:-s]]
    return dict(L=L, C=Cl, F=F, N=N, A=A, B=B, raw=raw, bad=bad)


def beat_flags(xn, q, bad):
    """RH_SQ_* bits per classified beat, as stream_proc classify(): 1 = window touches a bad block,
    2 = a bad block since the previous beat."""
    b0 = int(q["n"][0]) // BLK
    nb = int(q["n"][-1]) // BLK - b0 + 1
    dense = np.zeros(nb + 1, int)
    dense[q["n"] // BLK - b0] = bad
    cum = np.r_[0, np.cumsum(dense)]

    def any_bad(a, b):  # blocks of samples a..b
        ia = np.clip(a // BLK - b0, 0, nb)
        ib = np.clip(b // BLK - b0, -1, nb - 1)
        long = b // BLK - a // BLK >= 64  # longer than the C history (SQ_HIST): counted as bad there
        return long | ((ib >= ia) & (cum[np.maximum(ib + 1, 0)] - cum[ia] > 0))

    xn = np.asarray(xn, np.int64)
    beat = any_bad(np.maximum(xn - 90, 0), xn + 216)
    prev = np.r_[0, xn[:-1]]
    gap = (prev > 0) & any_bad(prev, xn)
    return beat.astype(int) | (gap.astype(int) << 1)


# ----------------------------------------------------------------------------- one record
class Rec:
    def __init__(self, name, log, truth, model, offsets, data_dir, rec_no, smoke):
        self.name = name
        q, xs, ms, cs, ws = parse(log)
        self.relearns = sum(int(e.split("=")[1]) for n, e in ws if n == -1)
        self.q, self.ws = q, [w for w in ws if w[0] >= 0]
        self.xn = np.array([x[0] for x in xs])
        self.mn = np.array([m[0] for m in ms])
        self.ml = np.array([m[1] for m in ms])
        if truth is not None:
            t = np.load(truth)
            lab, annot = t["lab"], t["annot"]
            srcclip = t["srcclip"] if "srcclip" in t.files else np.zeros(len(lab), bool)
        else:
            lab, annot, srcclip = None, None, None
        bidx = q["n"] // BLK
        self.lab = lab[np.clip(bidx, 0, len(lab) - 1)] if lab is not None else np.array(["clean"] * len(bidx))
        self.annot = annot[np.clip(bidx, 0, len(annot) - 1)] if annot is not None else np.zeros(len(bidx), bool)
        self.srcclip = srcclip[np.clip(bidx, 0, len(srcclip) - 1)] if srcclip is not None else np.zeros(len(bidx), bool)
        # scoring masks per block
        corrupted = self.lab != "clean"
        after = np.zeros(len(bidx), bool)
        ends = np.where(corrupted[:-1] & ~corrupted[1:])[0]
        for e in ends:
            after[e + 1:e + 1 + AFTER_S] = True
        self.clean_mask = ~corrupted & ~after & ~self.annot & ~self.srcclip & (q["n"] >= WARMUP_S * FS)
        self.mild_mask = np.isin(self.lab, MILD)
        # model classes
        if smoke:  # the C demo classifier's calls (C lines)
            self.pred = np.array([C.LABELS.index(c[1]) if c[1] in C.LABELS else 0 for c in cs])
            self.conf = np.ones(len(cs))
        else:  # the INT8 model on the hub's beats; cached next to the log (the beats do not depend on thresholds)
            cache = log[:-4] + "_preds.npz"
            if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(log):
                z = np.load(cache)
                self.pred, self.conf = z["pred"], z["conf"]
            else:
                ev = importlib.import_module("06_evaluate")
                inp = {"beat": np.stack([(x[2].astype(np.float32) + 128) / 255.0 for x in xs])[..., None],
                       "rr": np.array([x[1] for x in xs], np.float32)}
                pr = model.proba(inp)
                self.pred = ev.decide(pr, offsets)
                self.conf = pr[np.arange(len(pr)), self.pred] / np.maximum(pr.sum(1), 1e-9)
                np.savez(cache, pred=self.pred, conf=self.conf)
        self.unsure = np.isin(self.pred, (1, 2)) & (self.conf < 0.50)
        self.pre = np.array([x[1][0] for x in xs], np.float32)
        self.pre[0] = 0
        k = s3.match(self.xn, self.mn, int(0.15 * FS))
        self.truth_lab = np.where(k >= 0, self.ml[np.maximum(k, 0)], -1)  # -1 = false detection
        self.hours = (self.xn[-1] - self.xn[0]) / FS / 3600 if len(self.xn) else 0
        self.rec_no, self.data_dir, self.smoke = rec_no, data_dir, smoke

    def beat_lab(self):
        """Truth type of the block of each beat."""
        bi = np.searchsorted(self.q["n"], self.xn, side="right") - 1
        return self.lab[np.clip(bi, 0, len(self.lab) - 1)]

    def d(self, sq):
        """Input for 14_alert_check.monitor / score."""
        out = dict(n=self.xn, pre=self.pre, pred=self.pred, unsure=self.unsure, sq=sq, mn=self.mn, ml=self.ml,
                   hours=self.hours)
        if not self.smoke:
            rc = importlib.import_module("12_rhythm_check")
            out["rhythm_m"] = rc.rhythm_labels(self.rec_no, self.mn, self.data_dir)
        return out


def block_scores(recs, p):
    """Flag rate per corruption type, false flags on clean time (corrupted and clean records), latency."""
    tot = collections.Counter()
    hit = collections.Counter()
    lat = collections.defaultdict(list)
    per_rec = {}
    for r in recs:
        dd = decide(r.q, p)
        bad = dd["bad"]
        for t in set(r.lab) - {"clean"}:
            m = r.lab == t
            tot[t] += int(m.sum())
            hit[t] += int((bad & m).sum())
            starts = np.where(m & ~np.r_[False, m[:-1]])[0]
            for s0 in starts:
                f = np.where(bad[s0:s0 + SLOT])[0]
                lat[t].append(int(f[0]) if len(f) else SLOT)
        cm = r.clean_mask
        tot["clean"] += int(cm.sum())
        hit["clean"] += int((bad & cm).sum())
        sc = r.srcclip & ~(r.lab != "clean")
        tot["srcclip"] += int(sc.sum())
        hit["srcclip"] += int((bad & sc).sum())
        tot["annot"] += int(r.annot.sum())
        hit["annot"] += int((bad & r.annot).sum())
        per_rec[r.name] = 100.0 * (bad & cm).sum() / max(cm.sum(), 1)
        for k in "LCFNAB":
            tot["why_" + k] += int((dd[k] & cm).sum())
    res = {t: dict(blocks=tot[t], flagged=hit[t], pct=100.0 * hit[t] / tot[t] if tot[t] else None,
                   latency_s=float(np.median(lat[t])) if lat[t] else None) for t in list(BAD) + MILD + GREY
           if tot[t]}
    res["clean"] = dict(blocks=tot["clean"], flagged=hit["clean"], pct=100.0 * hit["clean"] / max(tot["clean"], 1))
    res["annotated_noisy"] = dict(blocks=tot["annot"], flagged=hit["annot"],
                                  pct=100.0 * hit["annot"] / tot["annot"] if tot["annot"] else None)
    res["clipped_in_record"] = dict(blocks=tot["srcclip"], flagged=hit["srcclip"],
                                    pct=100.0 * hit["srcclip"] / tot["srcclip"] if tot["srcclip"] else None)
    res["false_flag_cause"] = {k: tot["why_" + k] for k in "LCFNAB"}
    bad_se = [res[t]["pct"] for t in BAD if t in res]
    res["bad_mean_pct"] = float(np.mean(bad_se)) if bad_se else 0.0
    res["mild_pct"] = 100.0 * sum(hit[t] for t in MILD) / max(sum(tot[t] for t in MILD), 1)
    res["per_record_false_pct"] = per_rec
    res["relearns_clean"] = sum(r.relearns for r in recs if r.name.endswith("_clean"))
    res["relearns_noise"] = sum(r.relearns for r in recs if r.name.endswith("_noise"))
    return res


def outcome_scores(recs, p):
    """What the user sees in bad signal: single-beat alarms and pattern alerts, without vs with the gate."""
    al = importlib.import_module("14_alert_check")
    out = dict(bad_hours=0.0, clean_hours=0.0)
    keys = ["alarms_off", "alarms_on", "false_alarms_off", "false_alarms_on", "alerts_off", "alerts_on",
            "clean_beats", "clean_beats_gated", "clean_true_alarms", "clean_true_alarms_gated", "false_dets_bad"]
    for k in keys:
        out[k] = 0
    alert_names = set(al.ALERT.values())
    for r in recs:
        dd = decide(r.q, p)
        sq = beat_flags(r.xn, r.q, dd["bad"])
        bl = r.beat_lab()
        in_bad = np.isin(bl, BAD)
        in_clean = bl == "clean"
        out["bad_hours"] += float(np.isin(r.lab, BAD).sum()) / 3600
        out["clean_hours"] += float(r.clean_mask.sum()) / 3600
        alarm = np.isin(r.pred, (1, 2, 3)) & ~r.unsure
        false = alarm & (r.truth_lab != r.pred)
        gated = (sq & 1).astype(bool)
        out["alarms_off"] += int((alarm & in_bad).sum())
        out["alarms_on"] += int((alarm & in_bad & ~gated).sum())
        out["false_alarms_off"] += int((false & in_bad).sum())
        out["false_alarms_on"] += int((false & in_bad & ~gated).sum())
        out["false_dets_bad"] += int(((r.truth_lab < 0) & in_bad).sum())
        out["clean_beats"] += int(in_clean.sum())
        out["clean_beats_gated"] += int((in_clean & gated).sum())
        true_alarm = alarm & (r.truth_lab == r.pred) & in_clean
        out["clean_true_alarms"] += int(true_alarm.sum())
        out["clean_true_alarms_gated"] += int((true_alarm & gated).sum())
        # pattern alerts raised during bad signal or within 10 s after it
        bad_blk = np.isin(r.lab, BAD)
        near = bad_blk.copy()
        for s in range(1, 11):
            near[s:] |= bad_blk[:-s]
        bn = r.q["n"] // BLK

        def in_near(t):
            i = np.searchsorted(bn, t // BLK)
            return i < len(bn) and bn[i] == t // BLK and near[i]
        for tag, s_ in (("alerts_off", np.zeros(len(sq), int)), ("alerts_on", sq)):
            evs = al.monitor(r.d(s_), 12, 20)
            out[tag] += sum(1 for t, e in evs if e in alert_names and in_near(t))
    h, hc = max(out["bad_hours"], 1e-9), max(out["clean_hours"], 1e-9)
    out.update(alarms_off_per_h=out["alarms_off"] / h, alarms_on_per_h=out["alarms_on"] / h,
               false_alarms_off_per_h=out["false_alarms_off"] / h, false_alarms_on_per_h=out["false_alarms_on"] / h,
               alerts_off_per_h=out["alerts_off"] / h, alerts_on_per_h=out["alerts_on"] / h,
               clean_beats_gated_pct=100.0 * out["clean_beats_gated"] / max(out["clean_beats"], 1),
               clean_true_alarms_gated_pct=100.0 * out["clean_true_alarms_gated"] / max(out["clean_true_alarms"], 1))
    return out


def sweep(recs, p):
    """Each noise check alone (the others off): how much of each noise type it flags against clean time."""
    off = dict(p, hf=99, pp=99, corr=-9, clip=40)
    types = ["em6", "em0", "ma6", "ma0", "em18", "ma18"]
    print("\neach check alone on DS1 (% of seconds flagged; clean = monitoring time lost):")
    print("  check            " + "".join(f"{t:>7s}" for t in types) + "    clean")
    rows = [("hf", v, {}) for v in GRID["hf"][:-1]] + [("pp", v, {}) for v in GRID["pp"][:-1]] + \
           [("corr", v, {"beats": b}) for v in GRID["corr"][:-1] for b in GRID["beats"]] + \
           [("clip", v, {}) for v in GRID["clip"]]
    for k, v, extra in rows:
        r = block_scores(recs, dict(off, **{k: v}, **extra))
        tag = f"{k} {v}" + (f" beats {extra['beats']}" if extra else "")
        print(f"  {tag:16s} " + "".join(f"{r[t]['pct']:7.1f}" if t in r else "      -" for t in types) +
              f"   {r['clean']['pct']:6.2f}" + (f"   clip slots {r['clip']['pct']:.1f}" if k == "clip" else ""))


def show_blocks(title, r, p):
    print(f"\n{title}: hf {p['hf']}, pp {p['pp']}, corr {p['corr']}, beats {p['beats']}, clip {p['clip']}, "
          f"flat {p['flat']} mV")
    print("  signal            seconds  flagged   %      median s to flag")
    for t in BAD + MILD + GREY:
        if t in r:
            v = r[t]
            tag = "bad " if t in BAD else "mild" if t in MILD else "grey"
            print(f"  {tag} {t:9s}  {v['blocks']:8d}  {v['flagged']:7d}  {v['pct']:5.1f}   {v['latency_s']:4.0f}")
    v = r["clean"]
    print(f"  clean             {v['blocks']:8d}  {v['flagged']:7d}  {v['pct']:5.2f}   <- monitoring time lost")
    if r["annotated_noisy"]["blocks"]:
        v = r["annotated_noisy"]
        print(f"  MIT-BIH '~' noisy {v['blocks']:8d}  {v['flagged']:7d}  {v['pct']:5.1f}   (annotators' noise marks, not scored)")
    if r["clipped_in_record"]["blocks"]:
        v = r["clipped_in_record"]
        print(f"  clipped in record {v['blocks']:8d}  {v['flagged']:7d}  {v['pct']:5.1f}   (the record itself reaches a rail "
              f"at 600 codes/mV; not scored)")
    print(f"  mean over bad types {r['bad_mean_pct']:.1f} %; mild noise flagged {r['mild_pct']:.1f} %; "
          f"false flags on clean time by check: " + ", ".join(f"{k} {v}" for k, v in r["false_flag_cause"].items()))
    if r.get("relearns_clean") is not None:
        print(f"  detector re-learned (no R-peak for 8 s in good signal): {r['relearns_clean']} times on the clean "
              f"records, {r['relearns_noise']} on the noisy ones")
    worst = sorted(r["per_record_false_pct"].items(), key=lambda x: -x[1])[:5]
    print("  most clean time flagged: " + ", ".join(f"{k} {v:.1f}%" for k, v in worst))


def show_outcome(o):
    print(f"\n  in bad signal ({o['bad_hours']:.2f} h):        gate off   gate on")
    print(f"    single-beat alarms (S/V/F)/h   {o['alarms_off_per_h']:8.0f}  {o['alarms_on_per_h']:8.0f}")
    print(f"      of which wrong /h            {o['false_alarms_off_per_h']:8.0f}  {o['false_alarms_on_per_h']:8.0f}")
    print(f"    pattern alerts /h              {o['alerts_off_per_h']:8.1f}  {o['alerts_on_per_h']:8.1f}")
    print(f"  in clean signal ({o['clean_hours']:.2f} h): beats gated {o['clean_beats_gated_pct']:.2f} %, "
          f"correct alarms gated {o['clean_true_alarms_gated_pct']:.2f} %")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--verify", type=int)
    ap.add_argument("--smoke", action="store_true")
    for k, v in DEFAULT.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    ap.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    ap.add_argument("--nstdb-dir", default=os.path.join(C.DATA, "nstdb"))
    ap.add_argument("--work", default=os.path.join(C.DATA, "sqi_check"))
    a = ap.parse_args()
    p = {k: getattr(a, k) for k in DEFAULT}
    os.makedirs(a.work, exist_ok=True)

    if a.smoke:
        ds1, ds2 = [9001, 9002], [9003, 9004]
        noise = {k: synth_noise(k, 650000, i) for i, k in enumerate(("em", "ma", "bw"))}
        model = offsets = None
    else:
        ds1, ds2 = C.DS1, C.DS2
        noise = {k: nstdb(k, a.nstdb_dir) for k in ("em", "ma", "bw")}
        ev = importlib.import_module("06_evaluate")
        model = ev.Model(a.tflite)
        opath = os.path.join(C.RESULTS, "offsets.json")
        offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    host_extra = ["--demo-classifier"] if a.smoke else []

    def source(rec):
        if a.smoke:
            x, r, sym = EA.synthetic_with_pvcs(30, 0.1, rec)
            return x, r, sym, np.zeros(len(x), bool)
        return load_mit(rec, a.data_dir)

    def get(rec, i, half, corrupted):
        tag = f"{rec}_{'noise' if corrupted else 'clean'}"
        d = os.path.join(a.work, tag)
        log = os.path.join(a.work, f"sim_{tag}.txt")
        truth = os.path.join(d, "truth.npz")
        stale = os.path.exists(log) and os.path.getmtime(log) < os.path.getmtime(s3.build_host())
        stale |= os.path.exists(truth) and "srcclip" not in np.load(truth).files
        if stale or not os.path.exists(log) or not os.path.exists(truth):  # new C code: simulate again
            src = source(rec)
            if corrupted:
                img = build(rec, i, half, noise, d, src)
            else:  # the record as it is
                os.makedirs(d, exist_ok=True)
                img = _clean_image(rec, src, d, np.array(["clean"] * (len(src[0]) // BLK), dtype=object))
            run_host(img, log, host_extra)
        return Rec(tag, log, truth, model, offsets, a.data_dir, rec, a.smoke)

    def load_set(recs, half):
        out = []
        for i, r in enumerate(recs):
            print(f"  record {r} ...", flush=True)
            out += [get(r, i, half, True), get(r, i, half, False)]
        return out

    if a.verify:
        recs = ds1 + ds2
        i = recs.index(a.verify) if a.verify in recs else 0
        r = get(a.verify, i % len(ds1) if a.verify in ds1 else i - len(ds1), 0 if a.verify in ds1 else 1, True)
        img = os.path.join(a.work, f"{a.verify}_noise", "ecg_record.bin")
        log = os.path.join(a.work, f"verify_{a.verify}.txt")
        args = ["--sq-hf", str(p["hf"]), "--sq-pp", str(p["pp"]), "--sq-corr", str(p["corr"]), "--sq-beats",
                str(p["beats"]), "--sq-flat", str(p["flat"]), "--sq-hold", str(p["hold"]), "--sq-clip", str(p["clip"])]
        if a.smoke:
            cls = host_extra
        else:  # the INT8 model's classes, replayed by the C code (lowercase = below the confidence floor)
            preds = os.path.join(a.work, f"preds_{a.verify}.txt")
            open(preds, "w").write("\n".join(C.LABELS[k].lower() if u else C.LABELS[k]
                                              for k, u in zip(r.pred, r.unsure)) + "\n")
            cls = ["--preds", preds, "--conf-floor", "0.5"]
        run_host(img, log, cls + args)
        q, xs, _, cs, ws = parse(log)
        py = decide(q, p)
        same_blocks = int((py["bad"] == q["bad"]).sum())
        sq = beat_flags([x[0] for x in xs], q, py["bad"])
        c_flag = np.array([c_[3] == "~" for c_ in cs])
        same_beats = int(((sq & 1).astype(bool) == c_flag).sum())
        al = importlib.import_module("14_alert_check")
        keep = set(al.ALERT.values()) | {"AF_END", "VFREQ_END", "SFREQ_END"}
        c_ev = [(n, e) for n, e in ws if e in keep]
        py_ev = [e for e in al.monitor(r.d(sq), 12, 20) if e[1] in keep]
        print(f"record {a.verify} with noise: blocks C == Python {same_blocks}/{len(q['n'])}, "
              f"beats '~' C == Python {same_beats}/{len(cs)}, alerts C {len(c_ev)} Python {len(py_ev)} "
              f"identical: {c_ev == py_ev}")
        diff = np.where(py["bad"] != q["bad"])[0][:5]
        for k in diff:
            print(f"  block at {q['n'][k]}: C {q['raw'][k]} bad={q['bad'][k]}  Python bad={py['bad'][k]}  "
                  f"hf_r {q['hf_r'][k]} pp_r {q['pp_r'][k]} corr {q['corr'][k]}")
        for x_, y_ in list(itertools.zip_longest(c_ev, py_ev))[:6]:
            if x_ != y_:
                print(f"  C {x_}   Python {y_}")
        return

    out = {"model": os.path.basename(a.tflite), "date": C.now(), "smoke": a.smoke}
    if a.tune:
        print("DS1 with noise (first run builds and simulates 2 x 22 records, about 10 min) ...")
        s1 = load_set(ds1, 0)
        sweep(s1, p)
        rows = []
        for hf, pp, corr, beats, clip in itertools.product(GRID["hf"], GRID["pp"], GRID["corr"], GRID["beats"],
                                                           GRID["clip"]):
            if corr < 0 and beats != GRID["beats"][0]:
                continue
            pp_ = dict(p, hf=hf, pp=pp, corr=corr, beats=beats, clip=clip)
            r = block_scores(s1, pp_)
            rows.append((r["bad_mean_pct"], -r["clean"]["pct"], -r["mild_pct"], pp_, r))
        ok = [x for x in rows if -x[1] <= MAX_FALSE]
        best = max(ok, key=lambda x: x[:3]) if ok else max(rows, key=lambda x: (x[1], x[0]))
        print(f"\nbest 6 on DS1 with clean time flagged <= {MAX_FALSE} % (objective: mean flag rate over the bad types):")
        for x in sorted(ok, key=lambda x: x[:3], reverse=True)[:6]:
            q_ = x[3]
            print(f"  hf {q_['hf']:5}  pp {q_['pp']:4}  corr {q_['corr']:4}  beats {q_['beats']}  clip {q_['clip']:2}   "
                  f"bad flagged {x[0]:5.1f} %   clean flagged {-x[1]:.2f} %   mild flagged {-x[2]:.1f} %")
        if not ok:
            print(f"  none keeps clean time flagged under {MAX_FALSE} %: took the fewest false flags")
        p = best[3]
        edge = [k for k in ("hf", "pp", "corr") if p[k] in (GRID[k][0], GRID[k][-2])]
        if edge:
            print(f"  note: best at the edge of the grid for {', '.join(edge)}")
        show_blocks("DS1 (tuning set)", best[4], p)
        o1 = outcome_scores(s1, p)
        show_outcome(o1)
        out["ds1"] = dict(blocks=best[4], outcome=o1)
    print("\nDS2 with noise (test) ...")
    s2 = load_set(ds2, 1)
    r2 = block_scores(s2, p)
    show_blocks("DS2 (test)", r2, p)
    o2 = outcome_scores(s2, p)
    show_outcome(o2)
    out.update(params=p, ds2=dict(blocks=r2, outcome=o2))
    if not a.smoke:  # feature 3 on the clean DS2 records, gate on: nothing real may be lost
        al = importlib.import_module("14_alert_check")
        clean = [r for r in s2 if r.name.endswith("_clean")]
        f3 = {}
        for tag, gate in (("gate off", False), ("gate on", True)):
            ds = [r.d(beat_flags(r.xn, r.q, decide(r.q, p)["bad"]) if gate else np.zeros(len(r.xn), int))
                  for r in clean]
            f3[tag] = al.score(ds, 12, 20)
            al.show(f"feature 3 alerts on clean DS2, signal-quality {tag}", f3[tag])
        out["ds2_clean_alerts"] = f3
    json.dump(out, open(os.path.join(C.RESULTS, "sqi_check.json"), "w"), indent=1, default=float)
    print(f"\nwrote {os.path.join(C.RESULTS, 'sqi_check.json')}")
    print(f"on the hub: sqi.c sq_default_config -> hf_ratio {p['hf']}, pp_ratio {p['pp']}, corr_min {p['corr']}, "
          f"bad_beats {p['beats']}, clip_n {p['clip']}  (hf / pp 99 or corr -9 = that check off; the same values work in C)")


def _clean_image(rec, src, d, lab):
    x, ann_s, ann_sym, annot = src
    codes = np.clip(np.round(2048 + (x - np.median(x)) * CPM), 0, 4095).astype("<u2")
    keep = [(int(s), y_) for s, y_ in zip(ann_s, ann_sym) if y_ in S.AAMI and 0 <= s < len(codes)]
    marks = b"".join(EA.MARK.pack(s, S.AAMI[y_]) for s, y_ in keep)
    payload = codes.tobytes() + marks
    header = EA.HEADER.pack(EA.AI_MAGIC, 1, EA.HEADER.size, FS, rec, len(codes), len(keep), CPM, 2048, 0,
                            zlib.crc32(payload), int(time.time()), 0)
    img = os.path.join(d, "ecg_record.bin")
    open(img, "wb").write(header + payload)
    nb = len(codes) // BLK
    annot_b = annot[:nb * BLK].reshape(nb, BLK).any(1)
    np.savez(os.path.join(d, "truth.npz"), lab=lab.astype(str), annot=annot_b, srcclip=src_clipped(x, nb))
    return img


if __name__ == "__main__":
    main()
