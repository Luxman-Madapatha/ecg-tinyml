#!/usr/bin/env python3
"""Stage 11: full-integer INT8 post-training quantisation, checked against the float model on validation.

  python 07_quantize.py models/cnn_b8_l3_k5_s0.keras
  python 07_quantize.py models/cnn_b8_l3_k5_s0.keras --qat      # only if the drop is over 1 F1 point
  -> models/model_int8.tflite, results/quant.json

QAT needs Keras 2: pip install tf-keras tensorflow-model-optimization, set TF_USE_LEGACY_KERAS=1,
then retrain the chosen config with 04_train.py in that same shell before running --qat.
"""
import argparse
import importlib
import json
import os

import numpy as np

import common as C

ev = importlib.import_module("06_evaluate")


def representative(tr, order=("beat", "rr"), n=800, seed=0):
    """n training beats with every class in them: they set each layer's value range."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(C.N_CLASSES):
        pool = np.where(tr["y"] == c)[0]
        idx += list(rng.choice(pool, min(len(pool), max(40, n // 10)), replace=False))
    idx += list(rng.choice(len(tr["y"]), max(0, n - len(idx)), replace=False))
    arrays = {"beat": tr["X"][idx][..., None].astype(np.float32), "rr": tr["rr"][idx].astype(np.float32)}

    def gen():
        for i in range(len(idx)):
            yield [arrays[name][i:i + 1] for name in order]     # in the converted model's own input order
    return gen


def input_order(tf, conv):
    """Convert once without quantisation and read which input slot is the beat and which the RR features:
    with two inputs the converted graph does not always keep the Keras order, and the calibrator feeds
    the representative data by slot, so a wrong guess puts RR into the convolution."""
    it = tf.lite.Interpreter(model_content=conv.convert())
    details = sorted(it.get_input_details(), key=lambda d: d["index"])
    return ["rr" if len(d["shape"]) == 2 else "beat" for d in details]


def convert(tf, model, tr):
    """Same paths as ml_bench.py: from_keras_model, else through a SavedModel. For each, find the input
    order first, then quantise with the representative data fed in that order."""
    def from_keras():
        return tf.lite.TFLiteConverter.from_keras_model(model)

    def from_saved_model():
        import tempfile
        d = tempfile.mkdtemp()
        model.export(d) if hasattr(model, "export") else tf.saved_model.save(model, d)
        return tf.lite.TFLiteConverter.from_saved_model(d)

    err = None
    for make in (from_keras, from_saved_model):
        try:
            order = input_order(tf, make())
            print(f"{make.__name__}: TFLite input order {order}")
            return configure(tf, make(), representative(tr, order))
        except Exception as e:
            err = e
            print(f"{make.__name__} failed: {str(e).splitlines()[0][:200]}")
    raise err


def configure(tf, conv, rep):
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--qat", action="store_true")
    p.add_argument("--qat-epochs", type=int, default=8)
    p.add_argument("--out", default=os.path.join(C.MODELS, "model_int8.tflite"))
    a = p.parse_args()
    import tensorflow as tf
    cfg = C.config()
    d = C.load_dataset()
    tr, va = C.subset(d, "train"), C.subset(d, "val")
    model = tf.keras.models.load_model(a.model)

    if a.qat:
        import tensorflow_model_optimization as tfmot
        model = tfmot.quantization.keras.quantize_model(model)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy")
        w = C.class_weights(tr["y"], cfg["class_weight_cap"], cfg["class_weight_power"], cfg["class_weight_override"])
        model.fit(C.make_sequence(tf, tr, cfg["batch"], cfg["aug"], 0, w), epochs=a.qat_epochs, verbose=1)

    data = convert(tf, model, tr)
    open(a.out, "wb").write(data)
    print(f"wrote {a.out}: {len(data) / 1024:.1f} kB")

    val_in = C.inputs(va)
    s_float = C.scores(va["y"], ev.Model(a.model).predict(val_in))
    q = ev.Model(a.out)
    s_int8 = C.scores(va["y"], q.predict(val_in))
    for name, det in q.ins.items():
        sc, zp = det["quantization"]
        print(f"input {name}: int8, scale {sc:.6f} (1/{1 / sc:.1f}), zero point {zp}")
    drop = 100 * (s_float["macro_f1"] - s_int8["macro_f1"])
    print(f"\nvalidation macro-F1: float {s_float['macro_f1']:.3f}  INT8 {s_int8['macro_f1']:.3f}  "
          f"drop {drop:.2f} points  -> {'PASS' if drop <= 1.0 else 'over 1 point: try --qat'}")
    for c in "NSVF":
        print(f"  Se {c}: float {s_float['se_' + c]:.3f}  INT8 {s_int8['se_' + c]:.3f}")
    json.dump({"source": a.model, "tflite": a.out, "qat": a.qat, "kb": round(len(data) / 1024, 1),
               "inputs": {k: list(map(float, v["quantization"])) for k, v in q.ins.items()},
               "val_float": s_float, "val_int8": s_int8, "drop_points": drop, "date": C.now()},
              open(os.path.join(C.RESULTS, "quant.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
