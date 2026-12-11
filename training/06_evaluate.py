#!/usr/bin/env python3
"""Stage 10: score a model (.keras float or .tflite INT8) with the AAMI metrics.

  python 06_evaluate.py models/cnn_b8_l3_k5_s0.keras                    # validation
  python 06_evaluate.py models/model_int8.tflite                          # the INT8 model, validation
  python 06_evaluate.py models/model_int8.tflite --causal                 # live-filter beats: the gap check
  python 06_evaluate.py models/model_int8.tflite --set ds2 --final        # the thesis number: run ONCE
  python 06_evaluate.py models/model_int8.tflite --npz stream_beats.npz   # beats the S3 cut (host_stream)
  python 06_evaluate.py models/<chosen>.keras --calibrate                 # tune S and V offsets on validation
  python 06_evaluate.py models/model_int8.tflite --offsets results/offsets.json   # score with them
  -> results/eval_<model>_<set>.json and a confusion-matrix PNG
"""
import argparse
import json
import os

import numpy as np

import common as C


class Model:
    """Wraps a .keras or .tflite model behind one predict(inputs) -> class ids."""

    def __init__(self, path):
        import tensorflow as tf
        self.tf, self.path = tf, path
        if path.endswith(".tflite"):
            # Reference kernels: bit-exact with TensorFlow Lite Micro on the S3 (checked with 11_golden_check.py).
            # The default (XNNPACK) rounds differently and moved some outputs by up to 21 LSB.
            self.it = tf.lite.Interpreter(model_path=path,
                                          experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
            self.it.allocate_tensors()
            self.ins = {("rr" if d["shape"][-1] == C.N_RR and len(d["shape"]) == 2 else "beat"): d
                        for d in self.it.get_input_details()}
            self.out = self.it.get_output_details()[0]
        else:
            self.keras = tf.keras.models.load_model(path)

    def quant(self, name, x):
        d = self.ins[name]
        s, z = d["quantization"]
        if d["dtype"] == np.float32 or s == 0:
            return x.astype(np.float32)
        return np.clip(np.round(x / s + z), -128, 127).astype(d["dtype"])

    def raw(self, inp, i):
        """One beat through the interpreter; returns the raw output tensor (int8 for INT8 models)."""
        for name, d in self.ins.items():
            self.it.set_tensor(d["index"], self.quant(name, inp[name][i:i + 1]))
        self.it.invoke()
        return self.it.get_tensor(self.out["index"])[0]

    def proba(self, inp):
        """Class probabilities (dequantised for INT8 models)."""
        if hasattr(self, "keras"):
            return self.keras.predict(inp, batch_size=1024, verbose=0)
        s, z = self.out["quantization"]
        raw = np.stack([self.raw(inp, i) for i in range(len(inp["beat"]))]).astype(np.float32)
        return (raw - z) * s if s else raw

    def predict(self, inp, offsets=None):
        return decide(self.proba(inp), offsets)


def decide(p, offsets=None):
    """Pick the class: argmax of log-probability + per-class offset (no offsets = plain argmax)."""
    if offsets is None:
        return p.argmax(1)
    return (np.log(np.maximum(p, 1e-6)) + np.asarray(offsets)).argmax(1)


def calibrate(p, y, metric="nsv_f1", lo=-3.0, hi=3.0, step=0.25, passes=3):
    """Coordinate search for the S and V offsets (N, F, Q stay 0) that maximise the metric on validation.
    F is left alone: 27 validation F beats would just be over-fitted."""
    b = np.zeros(C.N_CLASSES)
    best = C.scores(y, decide(p, b))[metric]
    for _ in range(passes):
        for c in (1, 2):
            for v in np.arange(lo, hi + 1e-9, step):
                t = b.copy()
                t[c] = v
                m = C.scores(y, decide(p, t))[metric]
                if m > best + 1e-9:
                    best, b = m, t
    return b, best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--set", default="val", choices=["val", "train", "ds2"])
    p.add_argument("--final", action="store_true", help="required for --set ds2")
    p.add_argument("--causal", action="store_true", help="use the causal-filtered copy of each beat")
    p.add_argument("--npz", help="score beats from another file (BeatSet layout), e.g. S3-cut beats")
    p.add_argument("--no-rr", action="store_true")
    p.add_argument("--calibrate", action="store_true", help="tune S/V offsets on validation -> results/offsets.json")
    p.add_argument("--offsets", help="apply offsets from this JSON file when scoring")
    a = p.parse_args()

    if a.npz:
        z = np.load(a.npz)
        d = {"X": z["samples"].astype(np.float32), "y": z["label"].astype(np.int64),
             "rr": C.rr_features(z["record"].astype(int), z["beat_idx"], z["rr_prev_ms"],
                                 z["rr_next_ms"] if "rr_next_ms" in z.files else np.zeros(len(z["label"])))}
        set_name = os.path.splitext(os.path.basename(a.npz))[0]
    else:
        if a.set == "ds2" and not a.final:
            raise SystemExit("DS2 is the test set: score it once, at the end, with --final")
        d = C.subset(C.load_dataset(), a.set)
        if a.causal:
            d["X"] = d["Xc"]
        set_name = a.set + ("_causal" if a.causal else "")
    if a.set == "ds2" and a.final:
        log = os.path.join(C.RESULTS, "ds2_log.txt")
        seen = open(log).read() if os.path.exists(log) else ""
        if os.path.basename(a.model) in seen:
            print(f"WARNING: {a.model} was already scored on DS2 (see {log}). Report the first result.")
        open(log, "a").write(f"{C.now()}  {a.model}\n")

    m = Model(a.model)
    tag = os.path.splitext(os.path.basename(a.model))[0]
    p = m.proba(C.inputs(d, not a.no_rr))
    if a.calibrate:
        if set_name != "val":
            raise SystemExit("calibrate on validation only (DS2 must stay untouched)")
        before = C.scores(d["y"], decide(p))
        b, _ = calibrate(p, d["y"])
        after = C.scores(d["y"], decide(p, b))
        out = os.path.join(C.RESULTS, "offsets.json")
        json.dump({"model": a.model, "offsets": b.tolist(), "factors": np.exp(b).tolist(),
                   "classes": list(C.LABELS), "before": before, "after": after, "date": C.now()},
                  open(out, "w"), indent=1)
        print("offsets N S V F Q: " + " ".join(f"{v:+.2f}" for v in b) +
              "   (on the S3: multiply each probability by " + " ".join(f"{v:.3f}" for v in np.exp(b)) + ")")
        C.print_scores(f"{tag} on val, plain argmax", before)
        C.print_scores(f"{tag} on val, with offsets", after)
        print(f"wrote {out}. Use them with --offsets {os.path.relpath(out, C.HERE)}")
        return
    offsets = json.load(open(a.offsets))["offsets"] if a.offsets else None
    s = C.scores(d["y"], decide(p, offsets))
    if offsets is not None:
        set_name += "_offsets"
    C.print_scores(f"{tag} on {set_name}", s)
    out = os.path.join(C.RESULTS, f"eval_{tag}_{set_name}.json")
    json.dump({"model": a.model, "set": set_name, "date": C.now(), **s}, open(out, "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(s["confusion"], float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5, 4.4))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(5), list(C.LABELS))
        ax.set_yticks(range(5), list(C.LABELS))
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{tag} on {set_name}: macro-F1 {s['macro_f1']:.3f}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out.replace(".json", ".png"), dpi=150)
    except ImportError:
        pass
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
