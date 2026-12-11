#!/usr/bin/env python3
"""Stages 1-4: load MLII + annotations, filter 0.5-40 Hz, resample to 125 Hz, cut 187-sample beats,
map symbols to the AAMI classes. Uses generator/sources.py, so the beats are cut exactly as in Part 2.

Also cuts a second copy of every beat with the CAUSAL filter the S3 uses live (Mode D), for stage 7.

  python 01_extract.py                 # downloads MIT-BIH to data/mitdb once (~100 MB), then extracts
  python 01_extract.py --records 100 208
  python 01_extract.py --window centered   # R-peak at sample 62: the P wave and QRS onset are in view
  -> data/beats.npz
"""
import argparse
import os
import time
import warnings

import numpy as np
from scipy import signal as sps

import common as C
import sources as src


def causal_y(sig, fs):
    sos = sps.butter(3, [0.5, 40.0], btype="band", fs=fs, output="sos")
    return sps.resample_poly(sps.sosfilt(sos, sig), src.FS_OUT, int(fs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--records", type=int, nargs="*", default=sorted(C.DS1 + C.DS2))
    p.add_argument("--out", default=os.path.join(C.DATA, "beats.npz"))
    p.add_argument("--window", default="kaggle", choices=["kaggle", "centered"],
                   help="kaggle: start at the R-peak, 1.2 x RR long (default); centered: 62 samples before R + 124 after")
    a = p.parse_args()
    import wfdb
    if not hasattr(src, "segment"):
        raise SystemExit(f"{src.__file__} is an old version without segment(): replace the generator folder "
                         "with the one in ecg-tinyml-ml-pipeline.zip")

    if not os.path.exists(os.path.join(a.data_dir, "100.hea")):
        print(f"downloading MIT-BIH to {a.data_dir} (about 100 MB, 5-15 min) ...")
        wfdb.dl_database("mitdb", a.data_dir)

    t0, sets, causal = time.time(), [], []
    for r in a.records:
        if r in C.PACED:
            continue
        path = os.path.join(a.data_dir, str(r))
        with warnings.catch_warnings():          # newer wfdb renamed these with a new signature;
            warnings.simplefilter("ignore", DeprecationWarning)      # the old names still work
            rec, ann = wfdb.rdrecord(path), wfdb.rdann(path, "atr")
        ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
        sig = np.nan_to_num(rec.p_signal[:, ch])
        b, _ = src.segment(src.preprocess(sig, rec.fs), ann.sample, ann.symbol, r, rec.fs, window=a.window)
        bc, _ = src.segment(causal_y(sig, rec.fs), ann.sample, ann.symbol, r, rec.fs, window=a.window)
        # align the causal copy beat by beat (a flat window can drop a beat in one copy only)
        pos = {int(k): i for i, k in enumerate(bc.beat_idx)}
        keep = np.array([int(k) in pos for k in b.beat_idx])
        b = b.take(keep)
        causal.append(bc.samples[[pos[int(k)] for k in b.beat_idx]])
        sets.append(b)
        print(f"record {r}: {len(b):5d} beats  " +
              " ".join(f"{c}={n}" for c, n in zip(C.LABELS, np.bincount(b.label, minlength=5))))

    beats = src.BeatSet.concat(sets)
    np.savez_compressed(a.out, window=np.array(a.window), samples_causal=np.concatenate(causal).astype(np.float32),
                        **{k: getattr(beats, k) for k in beats.__dataclass_fields__})
    n = np.bincount(beats.label, minlength=5)
    print(f"\nwindow: {a.window}")
    print(f"{len(beats)} beats from {len(sets)} records in {time.time() - t0:.0f} s -> {a.out}")
    print("totals: " + "  ".join(f"{c} {k}" for c, k in zip(C.LABELS, n)))


if __name__ == "__main__":
    main()
