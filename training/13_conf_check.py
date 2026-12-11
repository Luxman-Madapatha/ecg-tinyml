#!/usr/bin/env python3
"""Section 3, feature 2: the confidence floor.

An S or V call whose confidence (top probability, as the hub computes it) is below the floor is shown as
"unsure" instead of as an alarm. This script chooses the floor on the validation records and scores it on DS2
once, on the beats the hub cuts (the sims of 10_s3_check / 12_rhythm_check) and the INT8 model's outputs.

  python 13_conf_check.py                    # choose on validation (max 5 % of correct alarms lost), score DS2
  python 13_conf_check.py --max-loss 0.02    # a stricter rule
  python 13_conf_check.py --floor 0.7        # score DS2 with a given floor (no choosing)

Also reports the alarms left when the irregular-rhythm flag (feature 1, rhythm.c defaults) is applied too.
Writes results/conf_check.json.
"""
import argparse
import importlib
import json
import os

import numpy as np

import common as C

ev = importlib.import_module("06_evaluate")
s3 = importlib.import_module("10_s3_check")
rc = importlib.import_module("12_rhythm_check")
FS = 360
ABN = (1, 2, 3)  # S, V, F: the classes that raise an alarm
FLOORED = (1, 2)  # the floor applies to S and V only: real F calls are mostly low-confidence (validation F Se
                  # 0.07 -> 0 at floor 0.50 when F was floored too)


def load(rec, a, m, offsets):
    log = os.path.join(a.work, f"sim_{rec}.txt")
    if not os.path.exists(log):
        log = s3.run_record(rec, a.work, a.data_dir, [])
    _, xs, ms = s3.parse(log)
    n = np.array([x[0] for x in xs])
    inp = {"beat": np.stack([(x[3].astype(np.float32) + 128) / 255.0 for x in xs])[..., None],
           "rr": np.array([x[2] for x in xs], np.float32)}
    p = m.proba(inp)
    pred = ev.decide(p, offsets)
    conf = p[np.arange(len(p)), pred] / np.maximum(p.sum(1), 1e-9)  # as the hub: top probability / sum
    pre = np.array([x[2][0] for x in xs], np.float32)
    pre[0] = 0
    k = s3.match(n, np.array([v[0] for v in ms]), int(0.15 * FS))
    truth = np.where(k >= 0, np.array([v[1] for v in ms])[np.maximum(k, 0)], -1)
    keep = (n >= 10 * FS) & (truth >= 0)
    flag, _ = rc.run_monitor(dict(n=n, pred=pred, pre=pre), (0.15, 0.60, 20, 32))
    return dict(rec=rec, pred=pred[keep], conf=conf[keep], truth=truth[keep], af=flag[keep],
                hours=(n[-1] - n[0]) / FS / 3600)


def score(ds, floor):
    pred = np.concatenate([d["pred"] for d in ds])
    conf = np.concatenate([d["conf"] for d in ds])
    y = np.concatenate([d["truth"] for d in ds])
    af = np.concatenate([d["af"] for d in ds])
    hours = sum(d["hours"] for d in ds)
    abn = np.isin(pred, ABN)
    sure = abn & ((conf >= floor) | ~np.isin(pred, FLOORED))
    out = {"floor": floor, "hours": hours, "beats": int(len(y)), "unsure": int(np.sum(abn & ~sure))}
    out["false_alarms"] = int(np.sum(sure & (y == 0)))
    out["false_alarms_raw"] = int(np.sum(abn & (y == 0)))
    out["correct_alarms"] = int(np.sum(sure & (pred == y)))
    out["correct_alarms_raw"] = int(np.sum(abn & (pred == y)))
    # with the irregular-rhythm flag too: S calls inside a flagged stretch become one rhythm alert
    left = sure & ~((pred == 1) & af)
    out["false_alarms_with_af_flag"] = int(np.sum(left & (y == 0)))
    for c in ABN:
        L = C.LABELS[c]
        tp = int(np.sum(sure & (pred == c) & (y == c)))
        out[f"se_{L}"] = tp / max(int(np.sum(y == c)), 1)
        out[f"pp_{L}"] = tp / max(int(np.sum(sure & (pred == c))), 1)
        tp0 = int(np.sum(abn & (pred == c) & (y == c)))
        out[f"se_{L}_raw"] = tp0 / max(int(np.sum(y == c)), 1)
        out[f"pp_{L}_raw"] = tp0 / max(int(np.sum(abn & (pred == c))), 1)
    out["loss"] = 1 - out["correct_alarms"] / max(out["correct_alarms_raw"], 1)
    out["false_cut"] = 1 - out["false_alarms"] / out["false_alarms_raw"] if out["false_alarms_raw"] else 0.0
    return out


def show(title, r):
    h = r["hours"]
    print(f"\n{title}: floor {r['floor']:.2f}, {r['beats']} beats, {h:.1f} h")
    print(f"  false alarms (S/V/F called on N): {r['false_alarms_raw']} -> {r['false_alarms']}"
          f"  ({r['false_alarms_raw'] / h:.0f} -> {r['false_alarms'] / h:.0f} per hour, -{100 * r['false_cut']:.0f} %)")
    print(f"  with the irregular-rhythm flag too: {r['false_alarms_with_af_flag']} "
          f"({r['false_alarms_with_af_flag'] / h:.0f} per hour)")
    print(f"  correct alarms kept: {r['correct_alarms']} of {r['correct_alarms_raw']} "
          f"(-{100 * r['loss']:.1f} %);  shown as unsure: {r['unsure']}")
    print("  class   Se before -> after   +P before -> after")
    for L in "SVF":
        print(f"    {L}     {r[f'se_{L}_raw']:.3f} -> {r[f'se_{L}']:.3f}      {r[f'pp_{L}_raw']:.3f} -> {r[f'pp_{L}']:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--floor", type=float, help="use this floor instead of choosing one on validation")
    p.add_argument("--max-loss", type=float, default=0.05, help="most correct alarms the floor may cost on validation")
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--work", default=os.path.join(C.DATA, "s3_check"))
    a = p.parse_args()
    m = ev.Model(a.tflite)
    opath = os.path.join(C.RESULTS, "offsets.json")
    offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    out = {"model": os.path.basename(a.tflite), "date": C.now(), "max_loss": a.max_loss}

    floor = a.floor
    if floor is None:
        val = C.config()["val_records"]
        print(f"choosing the floor on the validation records {val} (rule: the highest floor that loses at most "
              f"{100 * a.max_loss:.0f} % of the correct alarms)")
        dv = [load(r, a, m, offsets) for r in val]
        rows = [score(dv, f) for f in np.round(np.arange(0.40, 0.96, 0.05), 2)]
        print("  floor   false alarms   cut    correct alarms lost   unsure")
        for r in rows:
            print(f"  {r['floor']:.2f}    {r['false_alarms']:6d}      -{100 * r['false_cut']:3.0f} %   "
                  f"{100 * r['loss']:5.1f} %               {r['unsure']}")
        ok = [r for r in rows if r["loss"] <= a.max_loss]
        floor = max(r["floor"] for r in ok) if ok else 0.0
        out["validation"] = rows
        show("validation", score(dv, floor))
    print("\nloading DS2 ...")
    d2 = [load(r, a, m, offsets) for r in C.DS2]
    r2 = score(d2, floor)
    show("DS2 (test, scored once)", r2)
    out.update(floor=float(floor), ds2=r2)
    json.dump(out, open(os.path.join(C.RESULTS, "conf_check.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(C.RESULTS, 'conf_check.json')}")
    print(f"to use it on the hub: SP_CONF_FLOOR {floor:.2f}f in stream_proc.h (or key u on the hub to try values)")


if __name__ == "__main__":
    main()
