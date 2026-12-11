#!/usr/bin/env python3
"""Stage 9: sweep the CNN shape, then rerun the best few with more seeds and without RR (ablation).

  python 05_sweep.py                 # 54 configs (base 4/8/16 x layers 2/3/4 x kernel 3/5/7 x plain/separable)
  python 05_sweep.py --quick         # 12 configs, for a first look (~30 min)
  python 05_sweep.py --top 3         # after the sweep: seeds 1 and 2 + an RR-off run for the 3 best
  python 05_sweep.py --plot          # results/sweep_f1_vs_size.png + a table of mean +- spread per config
Rerunning skips configs already in results/runs.csv, so the sweep can be stopped and resumed.
"""
import argparse
import csv
import importlib
import itertools
import os

import numpy as np

import common as C

train_mod = importlib.import_module("04_train")
RUNS = os.path.join(C.RESULTS, "runs.csv")


WINDOW = None   # set in main(): only runs made with the current window ...
OVERRIDE = None  # ... and the current class-weight override count


def rows():
    if not os.path.exists(RUNS):
        return []
    rs = list(csv.DictReader(open(RUNS)))
    rs = [r for r in rs if WINDOW is None or (r.get("window") or "kaggle") == WINDOW]
    return [r for r in rs if OVERRIDE is None or (r.get("cw_override") or "") == OVERRIDE]


def done_tags():
    return {r["tag"] for r in rows()}


def nsv(r):
    """Mean F1 of N, S, V (the selection score); older rows without it fall back to macro-F1."""
    return float(r.get("val_nsv_f1") or r["val_macro_f1"])


def cfg_key(r):
    return (int(r["base"]), int(r["layers"]), int(r["kernel"]), int(r["separable"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--top", type=int, default=0)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    cfg = C.config()

    global WINDOW, OVERRIDE
    data = C.load_dataset()
    WINDOW = C.window_of(data)
    OVERRIDE = " ".join(f"{c}={v:g}" for c, v in sorted(cfg["class_weight_override"].items()))
    print(f"window: {WINDOW}, class-weight override: '{OVERRIDE or 'none'}' "
          f"(runs.csv rows made with other settings are ignored)")
    if a.plot:
        return plot()
    if a.top:
        sweep = [r for r in rows() if r["model"] == "cnn" and r["seed"] == "0" and r["use_rr"] == "1"]
        best = sorted(sweep, key=lambda r: -float(r.get("val_nsv_f1") or r["val_macro_f1"]))[:a.top]
        specs = []
        for r in best:
            base = dict(model="cnn", base=int(r["base"]), layers=int(r["layers"]), kernel=int(r["kernel"]),
                        separable=bool(int(r["separable"])))
            specs += [dict(base, seed=s) for s in cfg["seeds"] if s != 0]
            specs.append(dict(base, seed=0, use_rr=False))
    else:
        grid = itertools.product([4, 8, 16], [2, 3, 4], [3, 5, 7], [False, True])
        if a.quick:
            grid = itertools.product([4, 8, 16], [2, 3], [5], [False, True])
        specs = [dict(model="cnn", base=b, layers=l, kernel=k, separable=s, seed=0) for b, l, k, s in grid
                 if not (s and l < 2)]
    have = done_tags()
    todo = [s for s in specs if train_mod.full_tag(s, cfg, WINDOW) not in have]
    print(f"{len(specs)} runs planned, {len(specs) - len(todo)} already done, {len(todo)} to run")
    for i, s in enumerate(todo, 1):
        print(f"\n##### run {i}/{len(todo)}")
        train_mod.train(s, cfg, data, verbose=0)
    plot()


def plot():
    rs = [r for r in rows() if r["model"] == "cnn"]
    if not rs:
        raise SystemExit("no sweep runs in results/runs.csv yet")
    groups = {}
    for r in rs:
        if r["use_rr"] == "1":
            groups.setdefault(cfg_key(r), []).append(r)
    print(f"\n{'config (base,layers,kernel,sep)':34s} {'weights':>8s} {'kB est':>7s} {'seeds':>5s} "
          f"{'F1 N,S,V':>15s} {'macro-F1':>15s}")
    table = []
    for k, g in groups.items():
        f = np.array([nsv(r) for r in g])
        m4 = np.array([float(r["val_macro_f1"]) for r in g])
        table.append((k, int(g[0]["weights"]), float(g[0]["int8_kb_est"]), len(f), f.mean(), f.std(), m4.mean()))
    for k, w, kb, n, m, sd, m4 in sorted(table, key=lambda t: t[1]):
        print(f"{str(k):34s} {w:8d} {kb:7.1f} {n:5d} {m:8.3f} +- {sd:.3f} {m4:9.3f}")
    best = max(table, key=lambda t: t[4])
    print(f"\nbest mean F1 (N,S,V): {best[0]} = {best[4]:.3f}; smallest within 0.01 of it: "
          f"{min([t for t in table if t[4] >= best[4] - 0.01], key=lambda t: t[1])[0]}")
    norr = [r for r in rs if r["use_rr"] == "0"]
    for r in norr:
        g = groups.get(cfg_key(r), [])
        if g:
            print(f"RR ablation {cfg_key(r)}: F1 N,S,V with RR {np.mean([nsv(x) for x in g]):.3f}, "
                  f"without {nsv(r):.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for sep, mk, lab in [(0, "o", "plain conv"), (1, "s", "separable")]:
            t = [x for x in table if x[0][3] == sep]
            ax.errorbar([x[2] for x in t], [x[4] for x in t], yerr=[x[5] for x in t], fmt=mk, label=lab,
                        capsize=3, ms=6)
        ax.set_xscale("log")
        ax.set_xlabel("estimated INT8 size (kB, log scale)")
        ax.set_ylabel("validation mean F1 (N, S, V)")
        ax.set_title("Sweep: pick the smallest model on the flat part")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = os.path.join(C.RESULTS, "sweep_f1_vs_size.png")
        fig.savefig(out, dpi=150)
        print(f"wrote {out}")
    except ImportError:
        print("matplotlib not installed: no plot")


if __name__ == "__main__":
    main()
