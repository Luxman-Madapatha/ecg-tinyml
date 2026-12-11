#!/usr/bin/env python3
"""Mode C: export one continuous ECG record for the ESP32-C5 analog player.

  python export_analog.py --record 100                 # MIT-BIH 100, full 30 min -> analog_image/
  python export_analog.py --record 100 --minutes 10
  python export_analog.py --synthetic --minutes 5      # no wfdb / internet needed (10 % V beats)

Outputs (in --out, default analog_image/):
  ecg_record.bin   flash image for the player's "ecgdata" partition (format: analog_fw/components/ecg_dsp/analog_image.h)
  annotations.csv  every played beat: mark index, sample, MIT-BIH symbol, AAMI label (the ground truth for scoring)
  record.txt       summary: scaling, clipping, flash command

The raw MLII signal is played (no filtering): the analog chain and the AD8232 do the filtering,
as they would for a real patient. Samples become 12-bit DAC codes: code = 2048 + mV * codes_per_mv.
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

import sources as S

AI_MAGIC = 0x41474345  # "ECGA"
HEADER = struct.Struct("<IHHHHIIfHHIII24x")   # analog_image.h ai_header_t (the u32 before the pad: packed_bytes)
MARK = struct.Struct("<IB3x")
PARTITION_SIZE = 0x200000
PARTITION_OFFSET = 0x190000
FS = 360


def synthetic_with_pvcs(minutes: float, pvc_frac: float, seed: int):
    """Gaussian-wave ECG at 360 Hz, 75 bpm, with premature ventricular beats (wide QRS, no P,
    inverted T, compensatory pause) at the given fraction. A test signal, not physiology."""
    rng = np.random.default_rng(seed)
    total = int((minutes or 5) * 60 * FS)
    t = np.arange(total) / FS
    x = 0.08 * np.sin(2 * np.pi * 0.2 * t)          # a little baseline wander
    rr0 = 0.8
    r_t, sym = [], []
    tr = 1.0
    while tr < total / FS - 1.5:
        v = rng.random() < pvc_frac and sym and sym[-1] == "N"
        if v:
            tr_v = tr - 0.3 * rr0                    # premature
            r_t.append(tr_v); sym.append("V")
            waves = [(0.0, 1.3, 0.04), (0.07, -0.55, 0.035), (0.33, -0.4, 0.08)]
            tr = tr_v + 1.6 * rr0                    # compensatory pause
            c0 = tr_v
        else:
            r_t.append(tr); sym.append("N")
            waves = [(-0.16, 0.15, 0.025), (-0.035, -0.12, 0.01), (0.0, 1.0, 0.012), (0.035, -0.25, 0.012), (0.30, 0.3, 0.06)]
            c0 = tr
            tr = tr + rr0 * (1 + 0.04 * rng.standard_normal())
        for off, amp, w in waves:
            c = c0 + off
            lo, hi = max(0, int((c - 5 * w) * FS)), min(total, int((c + 5 * w) * FS) + 1)
            x[lo:hi] += amp * np.exp(-0.5 * ((t[lo:hi] - c) / w) ** 2)
    return x, np.round(np.array(r_t) * FS).astype(int), sym


def pack_codes(codes: np.ndarray, zero_code: int = 2048) -> bytes:
    """Lossless packing (image version 2): per sample an int8 difference from the previous code
    (the first from zero_code), or 0x80 followed by the u16 code when the step is larger than 127."""
    c = codes.astype(np.int32)
    d = np.diff(np.r_[zero_code, c])
    small = np.abs(d) <= 127
    size = np.where(small, 1, 3)
    pos = np.r_[0, np.cumsum(size)[:-1]]
    out = np.zeros(int(size.sum()), np.uint8)
    out[pos[small]] = (d[small] & 0xFF).astype(np.uint8)
    big = ~small
    out[pos[big]] = 0x80
    out[pos[big] + 1] = (c[big] & 0xFF).astype(np.uint8)
    out[pos[big] + 2] = (c[big] >> 8).astype(np.uint8)
    return out.tobytes()


def unpack_codes(b: bytes, n: int, zero_code: int = 2048) -> np.ndarray:
    """Inverse of pack_codes (for the self-check)."""
    out, prev, i = np.empty(n, np.uint16), zero_code, 0
    for k in range(n):
        if b[i] == 0x80:
            prev = b[i + 1] | (b[i + 2] << 8)
            i += 3
        else:
            prev = (prev + (b[i] - 256 if b[i] > 127 else b[i])) & 0xFFFF
            i += 1
        out[k] = prev
    assert i == len(b)
    return out


def build_record(sig, ann_s, ann_sym, record, codes_per_mv=600.0, minutes=0.0, pack=False):
    """One record image (analog_image.h). Returns (image bytes, kept marks [(sample, symbol)], codes, clipped %)."""
    if minutes:
        sig = sig[:int(minutes * 60 * FS)]
    keep = [(int(s), y) for s, y in zip(ann_s, ann_sym) if y in S.AAMI and 0 <= s < len(sig)]
    centred = sig - np.median(sig)
    codes = np.round(2048 + centred * codes_per_mv)
    clipped = float(np.mean((codes < 0) | (codes > 4095)) * 100)
    codes = np.clip(codes, 0, 4095).astype("<u2")
    marks = b"".join(MARK.pack(s, S.AAMI[y]) for s, y in keep)
    samples = pack_codes(codes) if pack else codes.tobytes()
    payload = samples + marks
    header = HEADER.pack(AI_MAGIC, 2 if pack else 1, HEADER.size, FS, record, len(codes), len(keep), codes_per_mv,
                         2048, 0, zlib.crc32(payload), int(time.time()), len(samples) if pack else 0)
    return header + payload, keep, codes, clipped


def load(a):
    """Raw signal (mV) at 360 Hz, beat annotation samples and symbols."""
    if a.synthetic:
        x, r, sym = synthetic_with_pvcs(a.minutes, a.pvc, a.seed)
        return x, r, sym, 0
    import wfdb
    if a.data_dir and os.path.exists(os.path.join(a.data_dir, f"{a.record}.hea")):
        path, kw = os.path.join(a.data_dir, str(a.record)), {}
    else:
        path, kw = str(a.record), {"pn_dir": "mitdb"}
    rec = wfdb.rdrecord(path, **kw)
    ann = wfdb.rdann(path, "atr", **kw)
    if rec.fs != FS:
        sys.exit(f"record is {rec.fs} Hz, the player plays 360 Hz")
    ch = rec.sig_name.index(a.lead) if a.lead in rec.sig_name else 0
    return np.nan_to_num(rec.p_signal[:, ch]), np.asarray(ann.sample), list(ann.symbol), a.record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", type=int, default=100)
    p.add_argument("--synthetic", action="store_true", help="synthetic ECG instead of MIT-BIH")
    p.add_argument("--pvc", type=float, default=0.1, help="fraction of premature V beats in --synthetic")
    p.add_argument("--data-dir")
    p.add_argument("--lead", default="MLII")
    p.add_argument("--minutes", type=float, default=0, help="0 = whole record")
    p.add_argument("--codes-per-mv", type=float, default=600.0, help="must match the analog divider (see guide)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="analog_image")
    a = p.parse_args(argv)

    sig, ann_s, ann_sym, record = load(a)
    image, keep, codes, clipped = build_record(sig, ann_s, ann_sym, record, a.codes_per_mv, a.minutes)
    payload = image[HEADER.size:]
    if len(image) > PARTITION_SIZE:
        sys.exit(f"image {len(image)} B > partition {PARTITION_SIZE} B: use --minutes")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ecg_record.bin"), "wb") as f:
        f.write(image)
    with open(os.path.join(a.out, "annotations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mark", "sample", "symbol", "label"])
        for i, (s, y) in enumerate(keep):
            w.writerow([i, s, y, S.LABELS[S.AAMI[y]]])
    counts = np.bincount([S.AAMI[y] for _, y in keep], minlength=5)
    lines = [f"record {record}{' (synthetic)' if a.synthetic else ''}: {len(codes) / FS / 60:.1f} min, {len(codes)} samples at 360 Hz",
             f"beats (marks): {len(keep)}  N/S/V/F/Q = {'/'.join(map(str, counts))}",
             f"scaling: {a.codes_per_mv:g} codes per mV, 0 mV = code 2048, range +/-{2048 / a.codes_per_mv:.2f} mV",
             f"clipped samples: {clipped:.3f} %" + ("  <- high: lower --codes-per-mv and the divider to match" if clipped > 0.5 else ""),
             f"ecg_record.bin: {len(image)} B of {PARTITION_SIZE} B, CRC32 0x{zlib.crc32(payload):08X}",
             "", "Flash it (player C5 on COM9, ESP-IDF terminal, from analog_fw\\player):",
             "  parttool.py --port COM9 write_partition --partition-name ecgdata --input ..\\..\\generator\\analog_image\\ecg_record.bin",
             "or:", f"  esptool.py --chip esp32c5 --port COM9 write_flash 0x{PARTITION_OFFSET:X} ..\\..\\generator\\analog_image\\ecg_record.bin"]
    with open(os.path.join(a.out, "record.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
