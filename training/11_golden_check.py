#!/usr/bin/env python3
"""Why does the S3 golden self-test differ from Python? Re-runs the 40 golden beats through the INT8 model
with three TFLite kernel sets and compares each with golden.h (what 08_export wrote) and with the board.

  python 11_golden_check.py                     # uses models/model_int8.tflite and models/golden.h
  python 11_golden_check.py --board "1:90 -93 -128 -124 -128" "3:51 -57 -128 -123 -128"

  default   = what 08_export used (XNNPACK delegate on the PC)
  reference = TFLite's plain reference kernels (closest to TensorFlow Lite Micro on the S3)
  builtin   = optimized built-in kernels, no XNNPACK
"""
import argparse
import os
import re

import numpy as np
import tensorflow as tf

import common as C


def read_golden(path):
    txt = open(path).read()

    def arr(name, width):
        body = re.search(name + r"\[GOLDEN_N\]\[\d+\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
        return np.array([int(v) for v in re.findall(r"-?\d+", body)], np.int8).reshape(-1, width)

    return arr("golden_beat", C.N_SAMPLES), arr("golden_rr", C.N_RR), arr("golden_out", C.N_CLASSES)


def run(path, kind, beats, rrs):
    R = tf.lite.experimental.OpResolverType
    res = {"default": R.AUTO, "reference": R.BUILTIN_REF, "builtin": R.BUILTIN_WITHOUT_DEFAULT_DELEGATES}[kind]
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=res)
    it.allocate_tensors()
    ins = {("rr" if d["shape"][-1] == C.N_RR and len(d["shape"]) == 2 else "beat"): d for d in it.get_input_details()}
    out = it.get_output_details()[0]
    outs = []
    for b, r in zip(beats, rrs):
        it.set_tensor(ins["beat"]["index"], b.reshape(ins["beat"]["shape"]))
        it.set_tensor(ins["rr"]["index"], r.reshape(ins["rr"]["shape"]))
        it.invoke()
        outs.append(it.get_tensor(out["index"])[0].copy())
    return np.array(outs, np.int16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--golden", default=os.path.join(C.MODELS, "golden.h"))
    p.add_argument("--board", nargs="*", default=[], help='"beat:o0 o1 o2 o3 o4" from EVT,golden_diff lines')
    a = p.parse_args()

    beats, rrs, want = read_golden(a.golden)
    want = want.astype(np.int16)
    res = {k: run(a.tflite, k, beats, rrs) for k in ("default", "reference", "builtin")}
    print(f"{len(want)} golden beats from {a.golden}\n")
    print("kernel set   max |diff| vs golden.h   beats within 1 LSB   same predicted class")
    for k, o in res.items():
        d = np.abs(o - want).max(1)
        print(f"  {k:10s} {d.max():8d}              {np.sum(d <= 1):3d}/{len(d)}              "
              f"{np.sum(o.argmax(1) == want.argmax(1)):3d}/{len(d)}")
    d = np.abs(res["reference"] - res["default"]).max(1)
    print(f"\nreference vs default: max {d.max()} LSB, {np.sum(d > 1)} beats differ by more than 1")
    for s in a.board:
        i, vals = s.split(":")
        i, got = int(i), np.array([int(v) for v in vals.split()])
        print(f"\nbeat {i}: board   {got.tolist()}")
        for k, o in res.items():
            print(f"        {k:9s}{o[i].tolist()}   (max diff to board {np.abs(o[i] - got).max()})")


if __name__ == "__main__":
    main()
