#!/usr/bin/env python3
"""Part 2 mode A: stream labelled ECG beats over UDP, paced in real time by their RR intervals.

Examples
  # MIT-BIH record 208 in real time to the hub
  python ecg_gen.py --mode replay --record 208 --dst 192.168.1.50:5005

  # several records, 10x speed, noisy, 2 % loss, looped
  python ecg_gen.py --record 100,119,208 --speed 10 --noise bw,emg --snr 12 --loss 0.02 --loop

  # synthetic tachycardia to a receiver on this PC
  python ecg_gen.py --mode synthetic --hr 150 --beats 300 --dst 127.0.0.1:5005

  # beats already extracted to .npz (section 2.1)
  python ecg_gen.py --npz ../data/beats_ds2.npz --record 208,213

  # charts of every stage (pipeline, beats per class, packet, noise) saved to figs/, no streaming
  python ecg_gen.py --record 208 --figs figs --noise-sweep --charts-only
"""
from __future__ import annotations

import argparse
import csv
import signal
import socket
import sys
import time

import numpy as np

import packet as P
import sources as S


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("source")
    src.add_argument("--mode", choices=["replay", "synthetic"], default="replay")
    src.add_argument("--record", default="100", help="MIT-BIH record(s), comma-separated, e.g. 100,208")
    src.add_argument("--npz", help="replay beats from this .npz instead of reading MIT-BIH with wfdb")
    src.add_argument("--data-dir", help="local MIT-BIH folder (default: stream from PhysioNet)")
    src.add_argument("--lead", default="MLII")
    src.add_argument("--window", choices=["kaggle", "centered"], default="kaggle",
                     help="kaggle = start at R, 1.2xRR, zero-pad (matches the Kaggle CSVs)")
    src.add_argument("--notch", type=float, default=0, help="notch frequency in Hz, 0 = off")
    src.add_argument("--hr", type=float, default=72.0, help="synthetic heart rate, bpm")
    src.add_argument("--hrv", type=float, default=0.03, help="synthetic RR variability (fraction)")
    src.add_argument("--rhythm", choices=["normal", "afib"], default="normal")
    src.add_argument("--beats", type=int, default=600, help="synthetic beat count")

    nz = p.add_argument_group("noise")
    nz.add_argument("--noise", default="", help="comma list of bw, emg, mains")
    nz.add_argument("--snr", type=float, default=12.0, help="SNR in dB")
    nz.add_argument("--noise-stage", choices=["pre", "post"], default="pre",
                    help="pre = before the generator's band-pass (realistic), post = after it")
    nz.add_argument("--mains-hz", type=float, default=50.0)

    st = p.add_argument_group("stream")
    st.add_argument("--dst", default="127.0.0.1:5005", help="host:port")
    st.add_argument("--speed", type=float, default=1.0, help="1 = real time, 10 = 10x, 0 = unpaced")
    st.add_argument("--fmt", choices=["int8", "f32"], default="int8")
    st.add_argument("--q-scale", type=float, default=P.DEFAULT_Q_SCALE, help="must match the model input")
    st.add_argument("--q-zp", type=int, default=P.DEFAULT_Q_ZP, help="must match the model input")
    st.add_argument("--loop", action="store_true", help="restart the beat list when it ends")
    st.add_argument("--duration", type=float, default=0, help="stop after this many wall-clock seconds")
    st.add_argument("--max-beats", type=int, default=0)
    st.add_argument("--start-seq", type=int, default=0)

    ft = p.add_argument_group("fault injection")
    ft.add_argument("--loss", type=float, default=0.0, help="probability a packet is dropped")
    ft.add_argument("--burst-prob", type=float, default=0.0, help="probability a loss burst starts")
    ft.add_argument("--burst-len", type=int, default=5)
    ft.add_argument("--dup", type=float, default=0.0, help="probability a packet is sent twice")
    ft.add_argument("--reorder", type=float, default=0.0, help="probability a packet swaps with the next")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", default="tx_log.csv", help="CSV of every scheduled packet ('' = off)")
    p.add_argument("--quiet", action="store_true")
    vz = p.add_argument_group("charts (viz.py)")
    vz.add_argument("--show", action="store_true", help="open pipeline/beat/packet charts before streaming")
    vz.add_argument("--figs", help="save the charts as PNGs into this folder")
    vz.add_argument("--noise-sweep", action="store_true", help="also chart the signal at SNR 24/12/6/0 dB")
    vz.add_argument("--charts-only", action="store_true", help="make the charts, then exit without streaming")
    return p.parse_args(argv)


def load_beats(a, trace=None) -> S.BeatSet:
    """trace: optional dict filled with the first record's intermediate signals (for viz.plot_pipeline)."""
    kinds = [k.strip() for k in a.noise.split(",") if k.strip()]
    noise = S.noise_adder(kinds, a.snr, a.seed, a.mains_hz) if kinds else None
    notch = a.notch or None
    if a.mode == "synthetic":
        return S.synthetic(a.beats, a.hr, a.hrv, a.rhythm, a.seed, a.window, notch, noise, a.noise_stage, trace)
    records = [int(r) for r in a.record.split(",") if r.strip()]
    if a.npz:
        return S.load_npz(a.npz, records, noise)
    return S.BeatSet.concat([S.load_mitbih(r, a.data_dir, a.lead, a.window, notch, noise, a.noise_stage,
                                           trace if k == 0 else None) for k, r in enumerate(records)])


def make_charts(a, beats: S.BeatSet, trace: dict) -> None:
    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    import viz
    figs = []
    if trace:
        figs.append((viz.plot_pipeline(trace), "1_pipeline"))
    figs.append((viz.plot_beats(beats), "2_beats_per_class"))
    k = int(np.argmax(beats.label != 0)) if np.any(beats.label != 0) else 0
    figs.append((viz.plot_packet(beats, k, a.q_scale, a.q_zp), "3_packet"))
    if a.noise_sweep and trace:
        kinds = [x for x in a.noise.split(",") if x] or ["bw", "emg"]
        figs.append((viz.plot_noise_sweep(trace, kinds), "4_noise_sweep"))
    for fig, name in figs:
        path = viz.save_or_show(fig, name, a.figs, show=False)
        if path:
            print(f"[gen] chart saved: {path}", file=sys.stderr)
    if a.show:
        import matplotlib.pyplot as plt
        print("[gen] close the chart windows to start streaming", file=sys.stderr)
        plt.show()


def main(argv=None) -> int:
    a = parse_args(argv)
    trace = {} if (a.show or a.figs) else None
    beats = load_beats(a, trace)
    if len(beats) == 0:
        sys.exit("no beats to send")
    if a.show or a.figs:
        make_charts(a, beats, trace)
        if a.charts_only:
            return 0
    host, port = a.dst.rsplit(":", 1)
    addr = (host, int(port))
    fmt = P.FMT_INT8 if a.fmt == "int8" else P.FMT_F32
    rng = np.random.default_rng(a.seed + 1)
    med_rr = float(np.median(beats.rr_prev_ms[beats.rr_prev_ms > 0])) if np.any(beats.rr_prev_ms > 0) else 800.0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if host.endswith(".255"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    log_f = open(a.log, "w", newline="") if a.log else None
    log = csv.writer(log_f) if log_f else None
    if log:
        log.writerow(["seq", "t_wall", "t_stream_s", "record", "beat", "label", "rr_ms", "event", "late_ms"])

    stop = False

    def on_sigint(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, on_sigint)

    counts = {"sent": 0, "drop": 0, "drop_burst": 0, "dup": 0, "reorder": 0}
    seq = a.start_seq
    t_stream = 0.0
    burst_left = 0
    held = None  # (seq, bytes) waiting to be sent after the next packet
    max_late = 0.0
    t0 = time.perf_counter()
    t_report = t0
    n_sent_beats = 0
    print(f"[gen] {len(beats)} beats -> {a.dst}  speed {a.speed}x  fmt {a.fmt}  "
          f"{P.PACKET_SIZE[fmt]} B/packet", file=sys.stderr)

    def send(data: bytes):
        sock.sendto(data, addr)
        counts["sent"] += 1

    first = True
    while not stop:
        for i in range(len(beats)):
            if stop:
                break
            rr = float(beats.rr_prev_ms[i]) or med_rr  # first beat of a record: use the median
            if not first:
                t_stream += rr / 1000.0
            first = False
            late = 0.0
            if a.speed > 0:
                target = t0 + t_stream / a.speed
                now = time.perf_counter()
                if target > now:
                    time.sleep(target - now)
                late = time.perf_counter() - target
                max_late = max(max_late, late)

            data = P.pack(seq, beats.record[i], beats.beat_idx[i], beats.label[i], rr,
                          beats.samples[i], fmt, a.q_scale, a.q_zp)
            if burst_left > 0:
                burst_left -= 1
                event = "drop_burst"
            elif a.burst_prob and rng.random() < a.burst_prob:
                burst_left = a.burst_len - 1
                event = "drop_burst"
            elif a.loss and rng.random() < a.loss:
                event = "drop"
            elif a.reorder and held is None and rng.random() < a.reorder:
                held = (seq, data)
                event = "reorder"
            else:
                send(data)
                event = "sent"
                if a.dup and rng.random() < a.dup:
                    send(data)
                    event = "dup"
                if held is not None:
                    send(held[1])
                    held = None
            counts[event] = counts.get(event, 0) + (event != "sent")
            if log:
                log.writerow([seq, f"{time.time():.6f}", f"{t_stream:.3f}", int(beats.record[i]),
                              int(beats.beat_idx[i]), P.LABEL_NAMES[beats.label[i]], round(rr), event,
                              f"{late * 1000:.3f}"])
            seq = (seq + 1) & 0xFFFFFFFF
            n_sent_beats += 1

            now = time.perf_counter()
            if not a.quiet and now - t_report >= 10:
                t_report = now
                print(f"[gen] t={now - t0:7.1f}s seq={seq} packets={counts['sent']} "
                      f"dropped={counts['drop'] + counts['drop_burst']} max_late={max_late * 1000:.1f}ms",
                      file=sys.stderr)
            if (a.duration and now - t0 >= a.duration) or (a.max_beats and n_sent_beats >= a.max_beats):
                stop = True
        if not a.loop:
            break

    if held is not None:  # never leave a held packet unsent
        send(held[1])
    if log_f:
        log_f.close()
    elapsed = time.perf_counter() - t0
    print(f"[gen] done: {n_sent_beats} beats scheduled, {counts['sent']} packets sent in {elapsed:.1f}s; "
          f"drop={counts['drop']} burst_drop={counts['drop_burst']} dup={counts['dup']} "
          f"reorder={counts['reorder']} max_late={max_late * 1000:.1f}ms  next seq={seq}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
