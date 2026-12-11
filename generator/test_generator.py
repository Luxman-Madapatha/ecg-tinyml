#!/usr/bin/env python3
"""Self-test: packet round-trip, segmentation, and a loopback UDP stream with and without faults.
Run:  python test_generator.py      (about 20 s, no network or MIT-BIH data needed)
"""
import csv
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import packet as P
import sources as S

HERE = os.path.dirname(os.path.abspath(__file__))


def test_packet_roundtrip():
    x = np.linspace(0, 1, P.N_SAMPLES)
    for fmt in (P.FMT_INT8, P.FMT_F32):
        data = P.pack(7, 208, 1234, 2, 812.4, x, fmt)
        assert len(data) == P.PACKET_SIZE[fmt]
        pkt = P.unpack(data)
        assert (pkt.seq, pkt.record, pkt.beat, pkt.label, pkt.rr_ms) == (7, 208, 1234, 2, 812)
        assert np.max(np.abs(pkt.as_float() - x)) <= (0.5 / 255 + 1e-6 if fmt == P.FMT_INT8 else 1e-6)
    assert P.PACKET_SIZE[P.FMT_INT8] == 204
    q = P.quantize(np.array([0.0, 1.0]))
    assert q.tolist() == [-128, 127]
    for bad in (b"\x00" * 204, P.pack(0, 0, 0, 0, 0, x)[:-1]):
        try:
            P.unpack(bad)
            raise AssertionError("bad packet accepted")
        except P.PacketError:
            pass


def test_synthetic_segmentation():
    for hr in (40, 72, 150):
        b = S.synthetic(n_beats=100, hr=hr, hrv=0.0, seed=1)
        assert len(b) >= 98, len(b)
        rr = np.median(b.rr_prev_ms[1:])
        assert abs(rr - 60000 / hr) < 5, (hr, rr)
        # kaggle window: R-peak (the maximum) sits at the start of the beat
        assert np.median(np.argmax(b.samples, axis=1)) <= 2
        assert b.samples.min() >= 0 and b.samples.max() <= 1
    af = S.synthetic(n_beats=200, hr=80, rhythm="afib", seed=2)
    nr = S.synthetic(n_beats=200, hr=80, seed=2)
    cv = lambda b: np.std(b.rr_prev_ms[1:]) / np.mean(b.rr_prev_ms[1:])
    assert cv(af) > 0.15 > cv(nr)


def test_segment_counts_and_labels():
    # Fake annotation stream: beats plus a non-beat symbol '+', which must be ignored.
    sig = np.zeros(360 * 20)
    r = np.arange(360, 360 * 19, 300)
    sig[r] = 1.0
    sym = ["N", "V", "A", "+", "F", "/"] * (len(r) // 6) + ["N"] * (len(r) % 6)
    y = S.preprocess(sig)
    beats, skipped = S.segment(y, r, sym, record=999)
    n_beats = sum(s in S.AAMI for s in sym)
    assert len(beats) + skipped == n_beats
    assert set(beats.label.tolist()) <= {0, 1, 2, 3, 4}


def run_stream(extra, n=200, speed=40.0):
    tmp = tempfile.mkdtemp()
    port = 5600 + np.random.randint(0, 300)
    rx = subprocess.Popen([sys.executable, "rx_check.py", "--port", str(port), "--idle-exit", "2",
                           "--speed", str(speed), "--log", os.path.join(tmp, "rx.csv"),
                           "--save", os.path.join(tmp, "rx.npz")],
                          cwd=HERE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.8)
    tx = subprocess.run([sys.executable, "ecg_gen.py", "--mode", "synthetic", "--beats", str(n),
                         "--speed", str(speed), "--dst", f"127.0.0.1:{port}", "--quiet",
                         "--log", os.path.join(tmp, "tx.csv")] + extra,
                        cwd=HERE, capture_output=True, text=True, timeout=120)
    assert tx.returncode == 0, tx.stderr
    _, rx_err = rx.communicate(timeout=30)
    with open(os.path.join(tmp, "tx.csv")) as f:
        tx_rows = list(csv.DictReader(f))
    return rx.returncode, rx_err, tx_rows, tmp


def test_loopback_clean():
    code, err, tx_rows, tmp = run_stream([])
    assert code == 0 and "PASS" in err, err
    z = np.load(os.path.join(tmp, "rx.npz"))
    assert len(z["seq"]) == len(tx_rows)
    print(err.split("---- summary ----")[1])


def test_loopback_faults():
    code, err, tx_rows, _ = run_stream(["--loss", "0.05", "--burst-prob", "0.01", "--dup", "0.03",
                                        "--reorder", "0.03", "--seed", "3"], n=400)
    dropped = sum(r["event"].startswith("drop") for r in tx_rows)
    dups = sum(r["event"] == "dup" for r in tx_rows)
    reorders = sum(r["event"] == "reorder" for r in tx_rows)
    assert code == 1 and "FAIL" in err
    # Gaps at the very end of the stream are invisible to the receiver (no later seq), so compare
    # against drops before the last received packet.
    assert f"duplicates       : {dups}" in err, err
    missing = int(err.split("missing (gaps)   :")[1].split()[0])
    last_ok = max(int(r["seq"]) for r in tx_rows if not r["event"].startswith("drop"))
    assert missing == sum(r["event"].startswith("drop") and int(r["seq"]) < last_ok for r in tx_rows)
    print(f"faults: dropped={dropped} dup={dups} reorder={reorders} -> rx missing={missing}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
