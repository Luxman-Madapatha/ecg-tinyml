#!/usr/bin/env python3
"""PC-side UDP receiver that checks the beat stream before the ESP32 hub exists.

Validates every packet, counts gaps / duplicates / out-of-order packets, measures arrival
jitter against rr_ms, and prints PASS/FAIL for the plan's check (N minutes, zero seq gaps).

  python rx_check.py --port 5005 --min-duration 600          # 10-minute pass check at 1x
  python rx_check.py --port 5005 --speed 10 --save rx.npz    # keep received beats for overlays
  python rx_check.py --port 5005 --live                       # live chart window
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time

import numpy as np

import packet as P


class Stats:
    def __init__(self):
        self.seen: set[int] = set()
        self.first_seq = None
        self.max_seq = None
        self.received = self.dups = self.out_of_order = self.bad = self.restarts = 0
        self.jitter_ms: list[float] = []
        self.labels = np.zeros(5, int)
        self.t_first = self.t_last = None

    @property
    def missing(self) -> int:
        if self.max_seq is None:
            return 0
        return (self.max_seq - self.first_seq + 1) - len(self.seen)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--speed", type=float, default=1.0, help="generator speed, for the jitter figure")
    p.add_argument("--duration", type=float, default=0, help="exit after this many seconds")
    p.add_argument("--idle-exit", type=float, default=0, help="exit after this many seconds with no packets")
    p.add_argument("--min-duration", type=float, default=0, help="stream time needed for PASS")
    p.add_argument("--log", default="rx_log.csv", help="CSV of every packet ('' = off)")
    p.add_argument("--save", help="save received beats (float 0..1) and headers to this .npz")
    p.add_argument("--q-scale", type=float, default=P.DEFAULT_Q_SCALE)
    p.add_argument("--q-zp", type=int, default=P.DEFAULT_Q_ZP)
    p.add_argument("--live", action="store_true", help="live chart window (viz.LiveDashboard)")
    p.add_argument("--live-save", help="save the final live chart to this PNG (works without a display)")
    p.add_argument("--figs", help="after the run, save arrival/jitter charts (viz.plot_rx_log) here")
    p.add_argument("--tx-log", help="generator's tx_log.csv, to add send-to-receive latency to --figs")
    a = p.parse_args(argv)

    dash = None
    if a.live or a.live_save:
        import matplotlib
        if not a.live:
            matplotlib.use("Agg")
        import viz
        dash = viz.LiveDashboard(speed=a.speed)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind((a.bind, a.port))
    sock.settimeout(0.1 if dash else 0.5)
    t_draw = 0.0
    print(f"[rx] listening on {a.bind}:{a.port}", file=sys.stderr)

    log_f = open(a.log, "w", newline="") if a.log else None
    log = csv.writer(log_f) if log_f else None
    if log:
        log.writerow(["seq", "t_rx", "record", "beat", "label", "rr_ms", "fmt", "status"])

    st = Stats()
    saved = {"seq": [], "record": [], "beat": [], "label": [], "rr_ms": [], "samples": []}
    t_start = time.time()
    t_report = t_start
    prev_arrival = None
    try:
        while True:
            now = time.time()
            if a.duration and now - t_start >= a.duration:
                break
            if a.idle_exit and st.t_last and now - st.t_last >= a.idle_exit:
                break
            if now - t_report >= 10 and st.received:
                t_report = now
                print(f"[rx] {now - t_start:7.1f}s rx={st.received} missing={st.missing} dup={st.dups} "
                      f"ooo={st.out_of_order} bad={st.bad}", file=sys.stderr)
            if dash and a.live and now - t_draw >= 0.25:
                t_draw = now
                dash.refresh(st)
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            t_rx = time.time()
            try:
                pkt = P.unpack(data)
            except P.PacketError as e:
                st.bad += 1
                print(f"[rx] bad packet: {e}", file=sys.stderr)
                continue

            # A generator restart shows up as seq jumping far backwards: start a new session.
            if st.max_seq is not None and pkt.seq + 1000 < st.max_seq:
                print(f"[rx] seq restarted ({st.max_seq} -> {pkt.seq}); previous session: "
                      f"rx={st.received} missing={st.missing}", file=sys.stderr)
                restarts = st.restarts + 1
                st = Stats()
                st.restarts = restarts
                prev_arrival = None

            status = "ok"
            if pkt.seq in st.seen:
                st.dups += 1
                status = "dup"
            else:
                if st.max_seq is not None and pkt.seq < st.max_seq:
                    st.out_of_order += 1
                    status = "ooo"
                st.seen.add(pkt.seq)
                st.first_seq = pkt.seq if st.first_seq is None else min(st.first_seq, pkt.seq)
                st.max_seq = pkt.seq if st.max_seq is None else max(st.max_seq, pkt.seq)
                st.labels[pkt.label] += 1
                # jitter only between consecutive in-order packets
                if (status == "ok" and prev_arrival is not None and pkt.seq == prev_arrival[0] + 1
                        and a.speed > 0 and pkt.rr_ms):
                    st.jitter_ms.append((t_rx - prev_arrival[1]) * 1000 - pkt.rr_ms / a.speed)
                if status == "ok":
                    prev_arrival = (pkt.seq, t_rx)
                if a.save:
                    for k, v in (("seq", pkt.seq), ("record", pkt.record), ("beat", pkt.beat),
                                 ("label", pkt.label), ("rr_ms", pkt.rr_ms)):
                        saved[k].append(v)
                    saved["samples"].append(pkt.as_float(a.q_scale, a.q_zp))
            st.received += 1
            if dash and status != "dup":
                dash.add(pkt, t_rx, pkt.as_float(a.q_scale, a.q_zp))
            st.t_first = st.t_first or t_rx
            st.t_last = t_rx
            if log:
                log.writerow([pkt.seq, f"{t_rx:.6f}", pkt.record, pkt.beat, P.LABEL_NAMES[pkt.label],
                              pkt.rr_ms, pkt.fmt, status])
    except KeyboardInterrupt:
        pass
    finally:
        if log_f:
            log_f.close()

    span = (st.t_last - st.t_first) if st.t_first else 0.0
    j = np.abs(np.array(st.jitter_ms)) if st.jitter_ms else np.array([0.0])
    print("\n[rx] ---- summary ----", file=sys.stderr)
    print(f"  packets received : {st.received}   bad: {st.bad}   restarts: {st.restarts}", file=sys.stderr)
    if st.max_seq is not None:
        print(f"  seq range        : {st.first_seq} .. {st.max_seq}", file=sys.stderr)
    print(f"  missing (gaps)   : {st.missing}", file=sys.stderr)
    print(f"  duplicates       : {st.dups}   out-of-order: {st.out_of_order}", file=sys.stderr)
    print(f"  stream span      : {span:.1f} s", file=sys.stderr)
    print(f"  labels           : {dict(zip(P.LABEL_NAMES, st.labels.tolist()))}", file=sys.stderr)
    print(f"  |jitter| vs RR   : p50 {np.percentile(j, 50):.1f} ms  p99 {np.percentile(j, 99):.1f} ms  "
          f"max {j.max():.1f} ms", file=sys.stderr)
    if a.save and saved["seq"]:
        np.savez_compressed(a.save, **{k: np.array(v) for k, v in saved.items()})
        print(f"  saved            : {a.save}", file=sys.stderr)
    if dash:
        dash.refresh(st)
        if a.live_save:
            dash.save(a.live_save)
            print(f"  live chart       : {a.live_save}", file=sys.stderr)
    if a.figs and a.log and st.received:
        import matplotlib
        if not a.live:
            matplotlib.use("Agg")
        import viz
        path = viz.save_or_show(viz.plot_rx_log(a.log, a.tx_log, a.speed), "5_rx_check", a.figs)
        print(f"  chart            : {path}", file=sys.stderr)
    ok = st.received > 0 and st.missing == 0 and st.dups == 0 and st.bad == 0 and span >= a.min_duration
    print(f"  result           : {'PASS' if ok else 'FAIL'}", file=sys.stderr)
    if dash and a.live:
        import matplotlib.pyplot as plt
        print("[rx] close the chart window to exit", file=sys.stderr)
        plt.ioff()
        plt.show()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
