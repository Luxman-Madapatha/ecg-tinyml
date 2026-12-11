#!/usr/bin/env python3
"""Simulate the Mode C analog chain on a PC, to test the S3's detector and the scoring before any wiring.

  python simulate_chain.py --image ..\\..\\generator\\analog_image\\ecg_record.bin --out sim

Models: 12-bit DAC codes (zero-order hold) -> two 99.5 Hz RC low-pass stages -> 0.16 Hz AC coupling ->
1/834 divider -> electrode-level noise (white + 50 Hz) -> AD8232 (gain 1100, 0.5-40 Hz, centred at 1.65 V,
clipped to 0-3.3 V) -> S3 ADC (360 Hz, 12-bit over 0-3.1 V, +/-2 LSB noise).
The PWM carrier is not modelled: two RC stages attenuate it by about 92 dB (see the guide).

Writes sim/adc.bin (uint16 ADC codes at 360 Hz, what the S3 would read) and sim/truth_log.txt
(the S and M lines the S3 would log from the C5's SYNC and R-MARK wires).
"""
import argparse
import os
import struct
import sys

import numpy as np
from scipy import signal as sps

HEADER = struct.Struct("<IHHHHIIfHHII28x")
MARK = struct.Struct("<IB3x")
FS, UP = 360, 10


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="sim")
    p.add_argument("--noise-uv", type=float, default=10.0, help="white noise at the electrodes, uV rms")
    p.add_argument("--mains-uv", type=float, default=20.0, help="50 Hz pickup at the electrodes, uV amplitude")
    p.add_argument("--gain", type=float, default=1100.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    raw = open(a.image, "rb").read()
    (magic, ver, hs, fs, record, n, n_marks, cpm, zero, _, crc, _) = HEADER.unpack_from(raw)
    if magic != 0x41474345 or fs != FS:
        sys.exit("not an ecg_record.bin image")
    codes = np.frombuffer(raw, "<u2", n, hs).astype(float)
    off = hs + 2 * n
    marks = [MARK.unpack_from(raw, off + 8 * i)[0] for i in range(n_marks)]

    fsim = FS * UP
    v = np.repeat(codes, UP) * 3.3 / 4096                    # PWM average / DAC output, held per sample
    lp1 = sps.butter(1, 99.5, fs=fsim, output="sos")
    v = sps.sosfilt(lp1, sps.sosfilt(lp1, v))                 # two RC stages
    v = sps.sosfilt(sps.butter(1, 0.16, "high", fs=fsim, output="sos"), v)  # AC coupling
    v = v / 834.0                                             # divider: volts at LA-RA
    rng = np.random.default_rng(a.seed)
    t = np.arange(len(v)) / fsim
    v = v + a.noise_uv * 1e-6 * rng.standard_normal(len(v)) + a.mains_uv * 1e-6 * np.sin(2 * np.pi * 50 * t)
    bp = sps.butter(2, [0.5, 40], "band", fs=fsim, output="sos")
    out = np.clip(1.65 + a.gain * sps.sosfilt(bp, v), 0, 3.3)  # AD8232 module
    adc = out[UP // 2::UP][:n]                                # S3 samples at 360 Hz
    adc = np.clip(np.round(adc / 3.1 * 4095 + rng.integers(-2, 3, len(adc))), 0, 4095).astype("<u2")

    os.makedirs(a.out, exist_ok=True)
    adc.tofile(os.path.join(a.out, "adc.bin"))
    with open(os.path.join(a.out, "truth_log.txt"), "w") as f:
        f.write("S,0\n")
        for m in marks:
            f.write(f"M,{m}\n")
    print(f"{n} samples ({n / FS / 60:.1f} min), {n_marks} marks -> {a.out}/adc.bin, {a.out}/truth_log.txt")
    print(f"AD8232 output range {out.min():.2f}-{out.max():.2f} V; ADC codes {adc.min()}-{adc.max()}")


if __name__ == "__main__":
    main()
