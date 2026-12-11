#!/usr/bin/env python3
"""Stage 8, baseline: a random forest on the 4 RR features + a coarse copy of the beat (every 6th sample).
Every CNN must beat this on validation macro-F1 (selection gate 2).

  python 03_baseline.py            -> results/baseline.json (+ models/rf_model.h if emlearn is installed)
"""
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import common as C


def feats(d):
    return np.hstack([d["rr"], d["X"][:, ::6]])


def main():
    d = C.load_dataset()
    tr, va = C.subset(d, "train"), C.subset(d, "val")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=60, max_depth=10, min_samples_leaf=5, n_jobs=-1,
                                class_weight="balanced_subsample", random_state=0)
    rf.fit(feats(tr), tr["y"])
    s = C.scores(va["y"], rf.predict(feats(va)))
    C.print_scores("random forest, validation", s)
    rule = np.where(va["rr"][:, 2] < 0.85, 1, 0)        # "early beat = S", everything else N: a floor, not a model
    s_rule = C.scores(va["y"], rule)
    print(f"\nRR rule (ratio < 0.85 -> S): macro-F1 {s_rule['macro_f1']:.3f}, Se S {s_rule['se_S']:.2f}")
    json.dump({"random_forest": s, "rr_rule": s_rule, "seconds": time.time() - t0, "date": C.now()},
              open(os.path.join(C.RESULTS, "baseline.json"), "w"), indent=1)
    try:
        import emlearn
        emlearn.convert(rf, method="inline").save(file=os.path.join(C.MODELS, "rf_model.h"), name="rf_model")
        print("wrote models/rf_model.h (emlearn)")
    except ImportError:
        print("emlearn not installed: skipped the C export of the forest (optional)")
    print(f"done in {time.time() - t0:.0f} s -> results/baseline.json")


if __name__ == "__main__":
    main()
