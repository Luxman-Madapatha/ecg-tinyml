#!/usr/bin/env python3
"""Stages 5-6: four RR features per beat, then the inter-patient split by record.

  train = DS1 minus the validation records (config.json "val_records")
  val   = those 4-5 DS1 records: early stopping, the sweep, model choice
  ds2   = DS2: scored ONCE, at the end (06_evaluate.py --set ds2 --final)

  python 02_split.py   -> data/dataset.npz, results/class_counts.csv
"""
import os

import numpy as np

import common as C


def main():
    cfg = C.config()
    z = np.load(os.path.join(C.DATA, "beats.npz"))
    rec, y = z["record"].astype(int), z["label"].astype(np.int64)
    rr = C.rr_features(rec, z["beat_idx"], z["rr_prev_ms"], z["rr_next_ms"])            # stage 5

    val = set(cfg["val_records"])
    if not val <= set(C.DS1):
        raise SystemExit(f"val_records {sorted(val - set(C.DS1))} are not DS1 records")
    split = np.full(len(y), -1, np.int8)                                                     # stage 6
    split[np.isin(rec, list(set(C.DS1) - val))] = 0
    split[np.isin(rec, list(val))] = 1
    split[np.isin(rec, C.DS2)] = 2
    m = split >= 0
    names = ["train", "val", "ds2"]
    for i in range(3):
        for j in range(i + 1, 3):
            both = set(rec[split == i]) & set(rec[split == j])
            assert not both, f"records in both {names[i]} and {names[j]}: {both}"

    out = os.path.join(C.DATA, "dataset.npz")
    np.savez_compressed(out, X=z["samples"][m].astype(np.float32), Xc=z["samples_causal"][m].astype(np.float32),
                        n_valid=z["n_valid"][m], rr=rr[m], y=y[m], record=rec[m], beat_idx=z["beat_idx"][m],
                        split=split[m], window=z["window"] if "window" in z.files else np.array("kaggle"))

    path = os.path.join(C.RESULTS, "class_counts.csv")
    if os.path.exists(path):
        os.remove(path)
    print(f"{'set':6s} {'records':>7s} " + " ".join(f"{c:>7s}" for c in C.LABELS) + "   total")
    for i, n in enumerate(names):
        k = np.bincount(y[split == i], minlength=5)
        print(f"{n:6s} {len(set(rec[split == i])):7d} " + " ".join(f"{v:7d}" for v in k) + f" {k.sum():7d}")
        C.append_csv(path, {"set": n, "records": len(set(rec[split == i])), **dict(zip(C.LABELS, k.tolist())),
                            "total": int(k.sum())})
    print(f"\nRR features (train): mean pre {rr[split == 0, 0].mean():.3f} s, pre/local "
          f"{rr[split == 0, 2].mean():.2f}, post/local {rr[split == 0, 3].mean():.2f} (both near 1.0)")
    print(f"window: {z['window'] if 'window' in z.files else 'kaggle'}")
    print(f"no record in two sets; wrote {out} and {path}")


if __name__ == "__main__":
    main()
