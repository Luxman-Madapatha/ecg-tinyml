#!/usr/bin/env python3
"""Section 3: the hub's rhythm monitor (stream_fw/components/ecg_stream/rhythm.c) scored on MIT-BIH.

The monitor flags an irregular rhythm (possible atrial fibrillation) from the RR intervals, so the false S
beats that AF produces become one "irregular rhythm" alert. This script measures that on the same beats the
hub cuts (host_stream sim logs with X lines) and the INT8 model's classes for them:

  python 12_rhythm_check.py --tune          # choose the thresholds on DS1 (AF: 201, 203), then score DS2 once
  python 12_rhythm_check.py                 # score DS2 with the C defaults (or --nrmssd/--pdiff/--enter/--exit)
  python 12_rhythm_check.py --verify 221    # run the C code with the model's classes; check C == this script

Ground truth for AF: the MIT-BIH rhythm annotations ('(AFIB'), read from data/mitdb. Atrial flutter beats
('(AFL') are left out of the AF score (flutter is often regular).
Writes results/rhythm_check.json.
"""
import argparse
import importlib
import itertools
import json
import os
import subprocess

import numpy as np

import common as C

ev = importlib.import_module("06_evaluate")
s3 = importlib.import_module("10_s3_check")
FS = 360
DS1_AF, DS2_AF = [201, 203], [202, 210, 219, 221, 222]


# ----------------------------------------------------------------------------- the C monitor, in Python
class Rhythm:
    """Line-for-line port of rhythm.c (irregular rhythm part + counters). --verify checks it against the C."""

    def __init__(self, nrmssd=0.15, pdiff=0.60, enter=20, exit_=32, pause_s=2.0, win=16):
        self.c = dict(nrmssd=nrmssd, pdiff=pdiff, enter=enter, exit=exit_, pause=pause_s)
        self.win = win
        self.rr, self.prev, self.above, self.below, self.af = [], -2, 0, 0, False

    def beat(self, rr_s, cls, skip=False):
        """skip: bad signal since the previous beat (rh_beat's RH_SQ_GAP); a beat in bad signal is passed as cls 2"""
        c, ev_ = self.c, None
        valid = 0.2 < rr_s <= c["pause"] and cls != 2 and self.prev not in (2, -2) and not skip
        if valid:
            self.rr.append(np.float32(rr_s))
            x = np.array(self.rr[-self.win:], np.float32)
            irr = False
            if len(self.rr) >= self.win // 2:
                mean = np.float32(x.mean())
                d = np.diff(x)
                nr = np.sqrt(np.float32((d * d).sum()) / np.float32(len(x) - 1)) / mean
                pd = np.sum(np.abs(d) > np.float32(0.10) * mean) / (len(x) - 1)
                irr = nr > c["nrmssd"] and pd > c["pdiff"]
            if irr:
                self.above, self.below = self.above + 1, 0
            else:
                self.below, self.above = self.below + 1, 0
            if not self.af and self.above >= c["enter"]:
                self.af, ev_ = True, "AF_START"
            elif self.af and self.below >= c["exit"]:
                self.af, ev_ = False, "AF_END"
        self.prev = cls
        return ev_


# ----------------------------------------------------------------------------- data per record
def rhythm_labels(rec, n, data_dir):
    """For each beat sample index: 'AF', 'AFL' or 'other' from the record's rhythm annotations."""
    import warnings

    import wfdb
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ann = wfdb.rdann(os.path.join(data_dir, str(rec)), "atr")
    starts, rhy = [0], ["other"]
    for s, sym, aux in zip(ann.sample, ann.symbol, ann.aux_note):
        if sym == "+" and aux:
            a = aux.strip("\x00 ")
            starts.append(int(s))
            rhy.append("AF" if a.startswith("(AFIB") else "AFL" if a.startswith("(AFL") else "other")
    idx = np.searchsorted(np.array(starts), n, side="right") - 1
    return np.array(rhy)[idx]


def load(rec, a, m, offsets):
    log = os.path.join(a.work, f"sim_{rec}.txt")
    if not os.path.exists(log) or "X," not in open(log).read(4_000_000):
        log = s3.run_record(rec, a.work, a.data_dir, [])
    _, xs, ms = s3.parse(log)
    n = np.array([x[0] for x in xs])
    inp = {"beat": np.stack([(x[3].astype(np.float32) + 128) / 255.0 for x in xs])[..., None],
           "rr": np.array([x[2] for x in xs], np.float32)}
    pred = ev.decide(m.proba(inp), offsets)
    pre = np.array([x[2][0] for x in xs], np.float32)
    pre[0] = 0  # the C monitor sees the raw pre-RR: 0 for the first beat after a start
    mn = np.array([v[0] for v in ms])
    k = s3.match(n, mn, int(0.15 * FS))
    truth = np.where(k >= 0, np.array([v[1] for v in ms])[np.maximum(k, 0)], -1)
    keep = n >= 10 * FS
    return dict(rec=rec, n=n, pred=pred, pre=pre, truth=truth, keep=keep, log=log,
                rhythm=rhythm_labels(rec, n, a.data_dir))


def run_monitor(d, p):
    r = Rhythm(*p)
    flag, events = np.zeros(len(d["n"]), bool), []
    for i, (rr, c) in enumerate(zip(d["pre"], d["pred"])):
        e = r.beat(float(rr), int(c))
        flag[i] = r.af
        if e:
            events.append((int(d["n"][i]), e))
    return flag, events


def score(ds, p):
    """AF beats: Se / +P against '(AFIB'; false S alarms with and without the irregular-rhythm flag."""
    tp = fp = fn = 0
    s_false = s_false_kept = s_true = s_true_lost = 0
    starts_nonaf, hours, per = 0, 0.0, {}
    for d in ds:
        flag, events = run_monitor(d, p)
        k = d["keep"] & (d["rhythm"] != "AFL")
        af = d["rhythm"] == "AF"
        tp += int(np.sum(flag & af & k))
        fp += int(np.sum(flag & ~af & k))
        fn += int(np.sum(~flag & af & k))
        called_s = (d["pred"] == 1) & d["keep"] & (d["truth"] >= 0)
        s_false += int(np.sum(called_s & (d["truth"] != 1)))
        s_false_kept += int(np.sum(called_s & (d["truth"] != 1) & ~flag))
        s_true += int(np.sum(called_s & (d["truth"] == 1)))
        s_true_lost += int(np.sum(called_s & (d["truth"] == 1) & flag))
        h = (d["n"][-1] - d["n"][0]) / FS / 3600
        hours += h
        n_start = sum(1 for _, e in events if e == "AF_START")
        if not np.any(af):
            starts_nonaf += n_start
        per[d["rec"]] = dict(af_beats=int(np.sum(af & k)), flagged=int(np.sum(flag & k)),
                             af_starts=n_start, false_s=int(np.sum(called_s & (d["truth"] != 1))),
                             false_s_kept=int(np.sum(called_s & (d["truth"] != 1) & ~flag)))
    se, pp = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return dict(af_se=se, af_pp=pp, af_f1=2 * se * pp / max(se + pp, 1e-9), af_tp=tp, af_fp=fp, af_fn=fn,
                false_s=s_false, false_s_kept=s_false_kept, true_s=s_true, true_s_lost=s_true_lost,
                false_af_starts_in_non_af_records=starts_nonaf, hours=hours, per_record=per)


def show(title, r):
    print(f"\n{title}")
    print(f"  AF beats      : Se {r['af_se']:.3f}  +P {r['af_pp']:.3f}  F1 {r['af_f1']:.3f}   "
          f"(TP {r['af_tp']}, FP {r['af_fp']}, FN {r['af_fn']})")
    cut = f"{100 * (1 - r['false_s_kept'] / r['false_s']):.0f} % fewer false S alarms" if r["false_s"] else "none to cut"
    print(f"  false S beats : {r['false_s']} without the flag -> {r['false_s_kept']} with it ({cut})")
    print(f"  true S beats  : {r['true_s']}, of which {r['true_s_lost']} fall inside a flagged stretch")
    af_recs = [k for k, v in r["per_record"].items() if v["af_beats"]]
    hit = [k for k in af_recs if r["per_record"][k]["af_starts"]]
    print(f"  AF records alerted: {len(hit)}/{len(af_recs)}   AF alerts in records without AF: "
          f"{r['false_af_starts_in_non_af_records']} in {r['hours']:.1f} h of data")
    print("  record  AF beats  flagged  AF alerts  false S -> kept")
    for rec, v in r["per_record"].items():
        if v["af_beats"] or v["flagged"] or v["false_s"] > 20:
            print(f"  {rec:6d}  {v['af_beats']:8d}  {v['flagged']:7d}  {v['af_starts']:9d}  {v['false_s']:7d} -> {v['false_s_kept']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tune", action="store_true", help="grid search on DS1, then score DS2 with the best")
    p.add_argument("--verify", type=int, help="record: run the C monitor with the model's classes and compare")
    p.add_argument("--nrmssd", type=float, default=0.15)
    p.add_argument("--pdiff", type=float, default=0.60)
    p.add_argument("--enter", type=int, default=20)
    p.add_argument("--exit", type=int, default=32)
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--work", default=os.path.join(C.DATA, "s3_check"))
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    m = ev.Model(a.tflite)
    opath = os.path.join(C.RESULTS, "offsets.json")
    offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    params = (a.nrmssd, a.pdiff, a.enter, a.exit)

    if a.verify:
        d = load(a.verify, a, m, offsets)
        preds = os.path.join(a.work, f"preds_{a.verify}.txt")
        open(preds, "w").write("\n".join(C.LABELS[c] for c in d["pred"]) + "\n")
        img = os.path.join(a.work, str(a.verify), "ecg_record.bin")
        out = subprocess.run([s3.build_host(), "--image", img, "--preds", preds, "--af-nrmssd", str(a.nrmssd),
                              "--af-pdiff", str(a.pdiff), "--af-enter", str(a.enter), "--af-exit", str(a.exit), "--sq", "0"],
                             capture_output=True, text=True, check=True).stdout
        c_ev = [(int(l.split(",")[1]), l.split(",")[2]) for l in out.splitlines()
                if l.startswith("W,") and l.split(",")[2].startswith("AF_")]
        _, py_ev = run_monitor(d, params)
        print(f"record {a.verify}: C {len(c_ev)} AF events, Python {len(py_ev)}; identical: {c_ev == py_ev}")
        for x, y in itertools.zip_longest(c_ev[:8], py_ev[:8]):
            print(f"  C {x}   Python {y}")
        return

    out = {"model": os.path.basename(a.tflite), "date": C.now()}
    if a.tune:
        print("loading DS1 (sims are made on the first run, about 5 min) ...")
        ds1 = [load(r, a, m, offsets) for r in C.DS1]
        best, rows = None, []
        # nrmssd first value = the C default, so a tie keeps the default; pdiff / enter / exit go past the first
        # grid's edge; pdiff is lower than before because alternation-corrected differences are smaller
        grid = itertools.product([0.10, 0.06, 0.15], [0.5, 0.6, 0.7, 0.8], [8, 12, 16, 20], [16, 24, 32, 48])
        for nr, pd, en, ex in grid:
            if ex < en:
                continue
            r = score(ds1, (nr, pd, en, ex))
            # AF found well, and few AF alerts on the records that have no AF
            obj = r["af_f1"] - 0.02 * r["false_af_starts_in_non_af_records"]
            rows.append((obj, nr, pd, en, ex, r["af_f1"], r["false_af_starts_in_non_af_records"]))
            if best is None or obj > best[0]:
                best = (obj, (nr, pd, en, ex), r)
        print("best 5 on DS1 (objective = AF F1 - 0.02 x false AF alerts):")
        for row in sorted(rows, key=lambda x: -x[0])[:5]:
            print("  nrmssd %.2f  pdiff %.1f  enter %2d  exit %2d   AF F1 %.3f   false alerts %d" % row[1:])
        edge = [k for k, v, top in (("pdiff", best[1][1], 0.8), ("enter", best[1][2], 20), ("exit", best[1][3], 48))
                if v == top]
        if edge:
            print(f"  note: best at the edge of the grid for {', '.join(edge)}: widen it before trusting the result")
        params = best[1]
        show(f"DS1 (tuning set; AF records {DS1_AF}) with nrmssd {params[0]}, pdiff {params[1]}, "
             f"enter {params[2]}, exit {params[3]}", best[2])
        out["ds1"] = best[2]
    print("\nloading DS2 ...")
    ds2 = [load(r, a, m, offsets) for r in C.DS2]
    r2 = score(ds2, params)
    show(f"DS2 (test; AF records {DS2_AF}) with nrmssd {params[0]}, pdiff {params[1]}, enter {params[2]}, "
         f"exit {params[3]}", r2)
    out.update(params=dict(zip(["nrmssd", "pdiff", "enter", "exit"], params)), ds2=r2)
    json.dump(out, open(os.path.join(C.RESULTS, "rhythm_check.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(C.RESULTS, 'rhythm_check.json')}")
    if a.tune:
        print(f"to use these on the hub: rhythm.c rh_default_config -> af_nrmssd {params[0]}, af_pdiff {params[1]}, "
              f"af_enter {params[2]}, af_exit {params[3]}")


if __name__ == "__main__":
    main()
