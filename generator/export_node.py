#!/usr/bin/env python3
"""Mode B: export preset beat banks into one binary image for the ESP32-C5 virtual sensor node.

  python export_node.py                                   # all default presets -> node_image/
  python export_node.py --presets brady,tachy             # synthetic only (no wfdb / internet needed)
  python export_node.py --max-beats 1500 --data-dir ../data/mitdb

Outputs (in --out, default node_image/):
  beats.bin     flash image for the node's "beats" partition (format below, also in node_fw beat_image.h)
  manifest.csv  one row per stored beat: idx, preset, pos, record, beat, label, rr_ms, crc32 of the samples
  presets.txt   summary, plus the command that flashes beats.bin

Image format v1 (little-endian, packed):
  header  64 B   magic "ECGB" u32 | ver u16 | hdr_size u16 | n_presets u16 | beat_size u16 | n_beats u32 |
                 q_scale f32 | q_zp i8 | fmt u8 | reserved u16 | payload_crc32 u32 | created_unix u32 | 32 B pad
  presets 32 B each   name[24] | first u32 | count u32
  beats   196 B each  record u16 | beat u32 | label u8 | rr_ms u16 | 187 x int8
payload_crc32 = zlib CRC-32 of everything after the header.

rr_ms and the int8 samples are computed exactly as ecg_gen.py does (same quantize(), same
median-RR fill for the first beat of each record), so a node packet is byte-identical to the
Mode A packet for the same beat, apart from seq. One exception: the first beat of each record has
no previous beat, and its filled-in median RR is taken over the beats each mode holds, so that one
rr_ms can differ by a few ms (synthetic presets match exactly).
"""
from __future__ import annotations

import argparse
import csv
import os
import struct
import sys
import time
import zlib

import numpy as np

import packet as P
import sources as S

BI_MAGIC = 0x42474345  # "ECGB"
BI_VERSION = 1
HEADER = struct.Struct("<IHHHHIfbBHII32x")
PRESET = struct.Struct("<24sII")
BEAT = struct.Struct(f"<HIBH{P.N_SAMPLES}s")
PARTITION_SIZE = 0x200000  # must match node_fw/partitions.csv
PARTITION_OFFSET = 0x190000

# Button order on the node = order here.
# Records 208 and 119 (plan's PVC-rich choice) are in DS1, the inter-patient TRAINING set;
# pvc_ds2 uses DS2 test records 200 and 233 so on-device accuracy numbers stay honest.
DEFAULT_PRESETS = {
    "normal":  dict(records=[100]),
    "pvc":     dict(records=[208, 119]),
    "pvc_ds2": dict(records=[200, 233]),
    "brady":   dict(synthetic=dict(hr=45, hrv=0.03)),
    "tachy":   dict(synthetic=dict(hr=150, hrv=0.02)),
    "noisy":   dict(records=[100], noise="bw,emg", snr=6.0),
    "afib":    dict(synthetic=dict(hr=95, rhythm="afib")),
}
DEFAULT_ORDER = ["normal", "pvc", "brady", "tachy", "noisy"]  # the five from the plan


def build_preset(name: str, spec: dict, max_beats: int, data_dir, window: str, seed: int) -> S.BeatSet:
    noise = None
    if spec.get("noise"):
        noise = S.noise_adder(spec["noise"].split(","), spec.get("snr", 12.0), seed)
    if "synthetic" in spec:
        sy = spec["synthetic"]
        return S.synthetic(max_beats, sy.get("hr", 72), sy.get("hrv", 0.03), sy.get("rhythm", "normal"),
                           seed, window, None, noise, "pre")
    try:
        import wfdb  # noqa: F401
    except ImportError:
        sys.exit(f"preset {name!r} needs MIT-BIH: pip install wfdb (or use --presets brady,tachy,afib)")
    per = int(np.ceil(max_beats / len(spec["records"])))
    parts = []
    for r in spec["records"]:
        b = S.load_mitbih(r, data_dir, "MLII", window, None, noise, "pre")
        parts.append(b.take(slice(0, per)))  # contiguous beats, so the RR timing stays real
    return S.BeatSet.concat(parts).take(slice(0, max_beats))


def mode_a_rr(beats: S.BeatSet) -> np.ndarray:
    """rr_ms exactly as ecg_gen.py sends it: 0 (first beat of a record) -> median RR of the set."""
    rr = beats.rr_prev_ms.astype(float)
    med = float(np.median(rr[rr > 0])) if np.any(rr > 0) else 800.0
    rr = np.where(rr > 0, rr, med)
    return np.clip(np.round(rr), 0, 0xFFFF).astype(np.uint16)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--presets", default=",".join(DEFAULT_ORDER),
                   help=f"comma list in button order; available: {', '.join(DEFAULT_PRESETS)}")
    p.add_argument("--max-beats", type=int, default=1000, help="beats per preset")
    p.add_argument("--data-dir", help="local MIT-BIH folder (default: stream from PhysioNet)")
    p.add_argument("--window", choices=["kaggle", "centered"], default="kaggle")
    p.add_argument("--q-scale", type=float, default=P.DEFAULT_Q_SCALE)
    p.add_argument("--q-zp", type=int, default=P.DEFAULT_Q_ZP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="node_image")
    a = p.parse_args(argv)

    names = [n.strip() for n in a.presets.split(",") if n.strip()]
    unknown = [n for n in names if n not in DEFAULT_PRESETS]
    if unknown:
        sys.exit(f"unknown preset(s) {unknown}; available: {list(DEFAULT_PRESETS)}")

    banks = []
    for n in names:
        b = build_preset(n, DEFAULT_PRESETS[n], a.max_beats, a.data_dir, a.window, a.seed)
        banks.append((n, b, mode_a_rr(b)))
        print(f"[export] {n:8s} {len(b):5d} beats  "
              f"{dict(zip(P.LABEL_NAMES, np.bincount(b.label, minlength=5).tolist()))}", file=sys.stderr)

    preset_tbl, beat_blobs, rows = b"", [], []
    first = 0
    for n, b, rr in banks:
        preset_tbl += PRESET.pack(n.encode()[:23], first, len(b))
        q = P.quantize(b.samples, a.q_scale, a.q_zp)
        for k in range(len(b)):
            sam = q[k].tobytes()
            beat_blobs.append(BEAT.pack(int(b.record[k]), int(b.beat_idx[k]), int(b.label[k]), int(rr[k]), sam))
            rows.append([first + k, n, k, int(b.record[k]), int(b.beat_idx[k]), P.LABEL_NAMES[b.label[k]],
                         int(rr[k]), zlib.crc32(sam)])
        first += len(b)

    payload = preset_tbl + b"".join(beat_blobs)
    header = HEADER.pack(BI_MAGIC, BI_VERSION, HEADER.size, len(banks), BEAT.size, first,
                         a.q_scale, a.q_zp, P.FMT_INT8, 0, zlib.crc32(payload), int(time.time()))
    image = header + payload
    if len(image) > PARTITION_SIZE:
        sys.exit(f"image is {len(image)} B, partition is {PARTITION_SIZE} B: lower --max-beats or use fewer presets")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "beats.bin"), "wb") as f:
        f.write(image)
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "preset", "pos", "record", "beat", "label", "rr_ms", "crc32"])
        w.writerows(rows)
    summary = [f"beats.bin: {len(image)} B of {PARTITION_SIZE} B partition ({100 * len(image) / PARTITION_SIZE:.0f}%), "
               f"{first} beats, payload CRC32 0x{zlib.crc32(payload):08X}",
               f"int8 scale {a.q_scale} zero point {a.q_zp}", "", "button  preset    beats  N/S/V/F/Q"]
    for k, (n, b, _) in enumerate(banks):
        summary.append(f"{k:6d}  {n:8s} {len(b):6d}  {'/'.join(map(str, np.bincount(b.label, minlength=5)))}")
    summary += ["", "Flash it (node on COM5; IDF terminal):",
                f"  parttool.py --port COM5 write_partition --partition-name beats --input {a.out}/beats.bin",
                "or:", f"  esptool.py --chip esp32c5 --port COM5 write_flash 0x{PARTITION_OFFSET:X} {a.out}/beats.bin",
                "  (classic ESP32 node: --chip esp32)"]
    with open(os.path.join(a.out, "presets.txt"), "w") as f:
        f.write("\n".join(summary) + "\n")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
