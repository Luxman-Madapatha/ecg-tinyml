#!/usr/bin/env python3
"""Stage 8: train one candidate with the shared recipe (Adam 1e-3, class-weighted cross-entropy,
augmentation on the fly, early stopping on validation macro-F1).

  python 04_train.py --model small_cnn
  python 04_train.py --model ds_cnn
  python 04_train.py --model resnet
  python 04_train.py --model cnn --base 16 --layers 3 --kernel 5 --seed 1
  python 04_train.py --model small_cnn --no-rr          # ablation: RR input set to zero
  -> models/<tag>.keras, one row in results/runs.csv
"""
import argparse
import os
import time

import numpy as np

import common as C


def spec_tag(spec):
    if spec["model"] in ("ds_cnn", "resnet", "small_cnn"):
        t = spec["model"]
    else:
        t = f"cnn_b{spec['base']}_l{spec['layers']}_k{spec['kernel']}" + ("_sep" if spec.get("separable") else "")
    return t + ("" if spec.get("use_rr", True) else "_norr") + f"_s{spec.get('seed', 0)}"


def full_tag(spec, cfg, window):
    """Model name: shape + seed, then _ctr for the centred window and _cw<p> for non-default class weights."""
    if spec.get("tag"):
        return spec["tag"]
    tag = spec_tag(spec) + ("_ctr" if window == "centered" else "")
    if cfg["class_weight_power"] != 1.0:
        tag += f"_cw{cfg['class_weight_power']:g}"
    for c, v in sorted(cfg.get("class_weight_override", {}).items()):
        tag += f"_{c}{v:g}"
    return tag


def train(spec, cfg=None, data=None, verbose=1):
    """Train one model; returns the row written to results/runs.csv. Used by 05_sweep.py too."""
    import tensorflow as tf
    cfg = cfg or C.config()
    d = data or C.load_dataset()
    tr, va = C.subset(d, "train"), C.subset(d, "val")
    seed, use_rr = spec.get("seed", 0), spec.get("use_rr", True)
    tf.keras.utils.set_random_seed(seed)

    window = C.window_of(d)
    model = C.build(tf, spec, C.rr_stats(tr["rr"]), cfg["dropout"])
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["lr"]), loss="sparse_categorical_crossentropy")
    w = C.class_weights(tr["y"], cfg["class_weight_cap"], cfg["class_weight_power"], cfg["class_weight_override"])
    print("class weights N S V F Q: " + " ".join(f"{v:.2f}" for v in w))
    seq = C.make_sequence(tf, tr, cfg["batch"], cfg["aug"], seed, w, use_rr)
    val_in = C.inputs(va, use_rr)
    monitor = "val_nsv_f1" if cfg["early_stop_classes"] == "NSV" else "val_macro_f1"
    min_ep = int(cfg.get("min_epochs", 0))

    class Warmup(tf.keras.callbacks.Callback):
        """Hide the monitored score for the first min_epochs epochs, so an early lucky epoch can neither
        be kept as 'best' nor trigger learning-rate halving / early stopping."""
        def on_epoch_end(self, epoch, logs=None):
            if logs is not None and epoch + 1 < min_ep:
                logs[monitor] = -1.0 - (min_ep - epoch) * 1e-3      # steadily "improving", never best later

    cbs = [C.macro_f1_callback(tf, val_in, va["y"]), Warmup(),
           tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode="max", factor=0.5,
                                                patience=cfg["lr_patience"], min_lr=1e-5, verbose=1),
           tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=cfg["patience"],
                                            restore_best_weights=True)]
    tag = full_tag(spec, cfg, window)
    print(f"\n=== {tag}: {model.count_params()} weights, {C.macs(model) / 1e6:.3f} M MACs, "
          f"{len(tr['y'])} train beats, {len(va['y'])} val beats, window {window}, dropout {cfg['dropout']}, "
          f"early stop on {monitor} (from epoch {min_ep})")
    t0 = time.time()
    hist = model.fit(seq, epochs=cfg["epochs"], callbacks=cbs, verbose=verbose)
    secs = time.time() - t0
    s = C.scores(va["y"], model.predict(val_in, batch_size=1024, verbose=0).argmax(1))
    path = os.path.join(C.MODELS, tag + ".keras")
    model.save(path)
    row = {"date": C.now(), "tag": tag, "model": spec["model"], "base": spec.get("base", ""),
           "layers": spec.get("layers", ""), "kernel": spec.get("kernel", ""),
           "separable": int(bool(spec.get("separable"))), "use_rr": int(use_rr), "seed": seed,
           "cw_power": cfg["class_weight_power"],
           "cw_override": " ".join(f"{c}={v:g}" for c, v in sorted(cfg["class_weight_override"].items())), "window": window, "dropout": cfg["dropout"],
           "weights": model.count_params(), "macs": C.macs(model),
           "int8_kb_est": round(model.count_params() / 1024 + 4, 1),
           "epochs": len(hist.history["loss"]), "seconds": round(secs),
           "val_macro_f1": round(s["macro_f1"], 4), "val_nsv_f1": round(s["nsv_f1"], 4), **{f"se_{c}": round(s["se_" + c], 3) for c in "NSVF"},
           **{f"f1_{c}": round(s["f1_" + c], 3) for c in "NSVF"}, "path": os.path.relpath(path, C.HERE)}
    C.append_csv(os.path.join(C.RESULTS, "runs.csv"), row)
    C.print_scores(f"{tag}, validation (best epoch)", s)
    print(f"saved {path}  ({secs:.0f} s)")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="small_cnn", choices=["small_cnn", "cnn", "ds_cnn", "resnet"])
    p.add_argument("--base", type=int, default=8)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--kernel", type=int, default=5)
    p.add_argument("--separable", action="store_true")
    p.add_argument("--no-rr", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int)
    p.add_argument("--cw-power", type=float, help="class-weight power (default from config.json)")
    a = p.parse_args()
    cfg = C.config()
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.cw_power is not None:
        cfg["class_weight_power"] = a.cw_power
    spec = {"model": a.model, "seed": a.seed, "use_rr": not a.no_rr}
    if a.model == "small_cnn":
        spec.update(base=8, layers=3, kernel=5)
    elif a.model == "cnn":
        spec.update(base=a.base, layers=a.layers, kernel=a.kernel, separable=a.separable)
    train(spec, cfg)


if __name__ == "__main__":
    main()
