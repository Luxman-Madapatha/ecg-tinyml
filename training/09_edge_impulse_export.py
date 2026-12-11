#!/usr/bin/env python3
"""Optional: export the beats in Edge Impulse's CSV format, keeping the inter-patient split.

  DS1 (train + val records) -> edge_impulse/training/   upload with category "Training"
  DS2                       -> edge_impulse/testing/    upload with category "Testing"

One CSV per beat: columns timestamp (ms) and ecg, 8 ms apart (125 Hz). The label is the part of the
file name before the first dot (S.r201.b0123.csv -> "S"), which Edge Impulse reads automatically;
the record number stays in the name, so you can always trace a beat back to its patient.

  python 09_edge_impulse_export.py                  # beat only: 187 values per sample
  python 09_edge_impulse_export.py --with-rr        # + the 4 RR features as 4 extra values (191)
  python 09_edge_impulse_export.py --max-n 6000     # cap N beats per set (default 8000) to fit the free plan

N beats are sub-sampled (randomly, every record kept) because ~90 000 N beats would make the upload
and every training job slow; S, V, F and Q are all kept.
"""
import argparse
import os
import shutil

import numpy as np

import common as C


def write_set(d, folder, max_n, with_rr, rng):
    os.makedirs(folder, exist_ok=True)
    idx = np.arange(len(d["y"]))
    n_idx = idx[d["y"] == 0]
    if len(n_idx) > max_n:
        n_idx = rng.choice(n_idx, max_n, replace=False)
    keep = np.sort(np.concatenate([n_idx, idx[d["y"] != 0]]))
    t = np.arange(C.N_SAMPLES + (C.N_RR if with_rr else 0)) * 8
    for i in keep:
        v = d["X"][i]
        if with_rr:
            v = np.concatenate([v, d["rr"][i]])
        name = f"{C.LABELS[d['y'][i]]}.r{int(d['record'][i])}.b{int(d['beat_idx'][i]):05d}.csv"
        with open(os.path.join(folder, name), "w") as f:
            f.write("timestamp,ecg\n")
            f.writelines(f"{int(a)},{b:.5f}\n" for a, b in zip(t, v))
    k = np.bincount(d["y"][keep], minlength=5)
    print(f"{folder}: {len(keep)} files  " + "  ".join(f"{c} {n}" for c, n in zip(C.LABELS, k)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(C.HERE, "edge_impulse"))
    p.add_argument("--max-n", type=int, default=8000)
    p.add_argument("--with-rr", action="store_true")
    a = p.parse_args()
    d = C.load_dataset()
    print(f"window: {C.window_of(d)}")
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    rng = np.random.default_rng(0)
    ds1 = {k: (v[d["split"] < 2] if isinstance(v, np.ndarray) and v.ndim > 0 else v) for k, v in d.items()}
    write_set(ds1, os.path.join(a.out, "training"), a.max_n, a.with_rr, rng)
    write_set(C.subset(d, "ds2"), os.path.join(a.out, "testing"), a.max_n, a.with_rr, rng)
    print(f"\nupload: Studio > Data acquisition > Add data > Upload data: select the folder,\n"
          f"  training/ with 'Training', testing/ with 'Testing', and 'Infer from filename' as the label.")
    if a.with_rr:
        print("each sample = 187 beat values, then pre-RR, post-RR, pre/local, post/local (seconds, ratios)")


if __name__ == "__main__":
    main()
