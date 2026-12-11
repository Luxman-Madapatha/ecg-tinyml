#!/usr/bin/env python3
"""Mode B pass check: did the hub receive the same seq stream as Mode A, and what were latency and loss?

  python mode_b_check.py --hub hub_log.txt --node node_log.txt --manifest ../../generator/node_image/manifest.csv
  python mode_b_check.py ... --mode-a ../../generator/tx_log.csv --preset pvc    # compare with a Mode A run
  python mode_b_check.py ... --figs figs                                           # also save charts

Checks
  1. Seq stream at the hub: no gaps, no duplicates (out-of-order is reported).
  2. Content: every received beat equals the stored beat (record, beat, label, rr_ms and a CRC of
     the 187 samples), so the hub got exactly what Mode A would send.
  3. Optional: the preset's beat sequence equals a Mode A tx_log.csv of the same records.
Logged (not pass/fail): node MAC failures (loss on air), round-trip latency from the hub's acks
(one-way is about half), MAC time per send, pacing lateness, RSSI.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np


# Expected field count and which fields must be integers, per line type. Serial lines can arrive
# garbled (e.g. when two prints overlap); those are skipped and counted instead of crashing.
FIELDS = {"TX": (11, (0, 1, 2, 3, 4, 6, 7, 8, 10)), "ACK": (3, (0, 1, 2)), "RX": (9, (0, 1, 2, 4, 5, 6))}


def read_log(path):
    out, garbled = {}, 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.rstrip("\n")
            _, _, line = raw.partition("|") if "|" in raw[:20] else ("", "", raw)
            parts = line.split(",")
            kind, rest = parts[0], parts[1:]
            if kind not in ("TX", "ACK", "RX", "STAT", "EVT", "BAD"):
                continue
            if kind in FIELDS:
                n, ints = FIELDS[kind]
                try:
                    if len(rest) != n:
                        raise ValueError
                    for i in ints:
                        int(rest[i])
                except ValueError:
                    garbled += 1
                    continue
            out.setdefault(kind, []).append(rest)
    out["_garbled"] = garbled
    return out


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hub", required=True, help="hub_log.txt from serial_log.py")
    p.add_argument("--node", help="node_log.txt (adds loss on air, latency and exact beat matching)")
    p.add_argument("--manifest", required=True, help="generator/node_image/manifest.csv")
    p.add_argument("--mode-a", help="tx_log.csv from ecg_gen.py run on the same records")
    p.add_argument("--preset", help="preset name to compare with --mode-a")
    p.add_argument("--figs", help="save charts here")
    p.add_argument("--out", default="mode_b_summary.txt")
    a = p.parse_args()

    with open(a.manifest, newline="") as f:
        man = list(csv.DictReader(f))
    first_of = {}
    for r in man:
        first_of.setdefault(r["preset"], int(r["idx"]))
    by_key = {}
    for r in man:
        by_key.setdefault((int(r["record"]), int(r["beat"])), []).append(r)

    hub = read_log(a.hub)
    rx = hub.get("RX", [])
    if not rx:
        sys.exit("no RX lines in the hub log: are both boards on the same channel? (see README)")
    seqs = np.array([int(r[0]) for r in rx])
    report = []
    say = report.append

    # 1. seq stream
    uniq = np.unique(seqs)
    expected = int(uniq.max() - uniq.min() + 1)
    missing = expected - len(uniq)
    dups = len(seqs) - len(uniq)
    ooo = sum(1 for r in rx if r[8] == "ooo")
    say(f"hub received       : {len(seqs)} packets, seq {uniq.min()}..{uniq.max()}")
    say(f"missing (gaps)     : {missing}  ({100 * missing / expected:.2f}% loss at the hub)")
    say(f"duplicates         : {dups}   out-of-order: {ooo}")
    say(f"bad packets        : {len(hub.get('BAD', []))}   garbled log lines skipped: {hub['_garbled']}")

    # 2. content
    node = read_log(a.node) if a.node else {}
    tx_by_seq = {int(r[0]): r for r in node.get("TX", [])}
    preset_names = list(first_of)  # manifest order = button order
    mism, checked = [], 0
    for r in rx:
        seq, rec, beat, lab, rr, crc = int(r[0]), int(r[1]), int(r[2]), r[3], int(r[4]), r[7].upper()
        if tx_by_seq:
            t = tx_by_seq.get(seq)
            if t is None:
                continue
            exp = man[first_of[preset_names[int(t[1])]] + int(t[2])]
            cands = [exp]
        else:
            cands = by_key.get((rec, beat), [])
        checked += 1
        ok = any(int(c["record"]) == rec and int(c["beat"]) == beat and c["label"] == lab
                 and int(c["rr_ms"]) == rr and f"{int(c['crc32']):08X}" == crc for c in cands)
        if not ok:
            mism.append(seq)
    say(f"content checked    : {checked} beats, {len(mism)} differ from the stored beats"
        + (f" (first seq {mism[:5]})" if mism else ""))

    # 3. Mode A comparison
    modea_ok = None
    if a.mode_a:
        if not a.preset:
            sys.exit("--mode-a needs --preset (which preset to compare)")
        with open(a.mode_a, newline="") as f:
            ma = [(int(r["record"]), int(r["beat"]), r["label"], int(r["rr_ms"])) for r in csv.DictReader(f)]
        mb = [(int(r["record"]), int(r["beat"]), r["label"], int(r["rr_ms"])) for r in man if r["preset"] == a.preset]
        if not mb:
            sys.exit(f"preset {a.preset!r} not in the manifest")
        # Compare record by record: a preset holds the first N beats of each of its records, while
        # Mode A sends every beat of one record before the next. The first beat of each record has no
        # previous beat; both modes fill its rr_ms with a median RR, which can differ, so it is skipped.
        n_cmp, diff = 0, []
        for rec in dict.fromkeys(r[0] for r in mb):
            xa = [r for r in ma if r[0] == rec]
            xb = [r for r in mb if r[0] == rec]
            n = min(len(xa), len(xb))
            for k in range(n):
                same = xa[k][:3] == xb[k][:3] and (k == 0 or xa[k][3] == xb[k][3])
                if not same:
                    diff.append((rec, k))
            n_cmp += n
        modea_ok = n_cmp > 0 and not diff
        say(f"Mode A vs preset   : {n_cmp} beats of '{a.preset}' compared record by record: "
            + ("identical (record, beat, label, rr_ms)" if modea_ok
               else f"{len(diff)} differ, first (record, position) {diff[:5]}"))

    # logged metrics from the node
    rtt = np.array([int(r[1]) for r in node.get("ACK", [])]) / 1000.0
    txs = node.get("TX", [])
    if txs:
        st = Counter(r[9] for r in txs)
        mac = np.array([int(r[10]) for r in txs if int(r[10]) >= 0]) / 1000.0
        late = np.array([int(r[8]) for r in txs]) / 1000.0
        lost = st.get("fail", 0) + st.get("err", 0) + st.get("nomem", 0) + st.get("timeout", 0)
        say(f"node sent          : {len(txs)}  status {dict(st)}  ({100 * lost / len(txs):.2f}% not delivered at MAC level)")
        say(f"MAC time per send  : p50 {pct(mac, 50):.2f} ms  p99 {pct(mac, 99):.2f} ms  (air time incl. retries)")
        say(f"pacing lateness    : p50 {pct(late, 50):.3f} ms  p99 {pct(late, 99):.3f} ms  max {late.max():.3f} ms")
    if len(rtt):
        say(f"round trip (ack)   : p50 {pct(rtt, 50):.2f} ms  p99 {pct(rtt, 99):.2f} ms  max {rtt.max():.2f} ms"
            f"  -> one-way about {pct(rtt, 50) / 2:.2f} ms")
        say(f"acks received      : {len(rtt)} of {len(txs) or '?'}")
    rssi = np.array([int(r[6]) for r in rx])
    say(f"RSSI at hub        : median {np.median(rssi):.0f} dBm  min {rssi.min()} dBm")

    passed = missing == 0 and dups == 0 and not mism and modea_ok is not False
    say(f"result             : {'PASS' if passed else 'FAIL'}  (no gaps, no duplicates, content identical"
        + (", same as Mode A" if a.mode_a else "") + ")")
    print("\n".join(report))
    with open(a.out, "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"(saved to {a.out})")

    if a.figs:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "generator"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import viz
        t = (np.array([int(r[5]) for r in rx]) - int(rx[0][5])) / 1e6
        fig, ax = plt.subplots(2, 2, figsize=(13, 7))
        fig.suptitle(f"Mode B (ESP-NOW) - {len(seqs)} packets, {missing} missing", x=0.01, ha="left")
        ax[0, 0].plot(t, seqs, ".", ms=3, color=viz.ACCENT)
        gaps = [int(r[0]) for r in rx if r[8].startswith("gap")]
        if gaps:
            ax[0, 0].plot(np.interp(gaps, seqs, t), gaps, "o", mfc="none", mec=viz.CRITICAL, label="after a gap")
            ax[0, 0].legend(loc="upper left")
        ax[0, 0].set_title("Seq at the hub vs time (straight line = no loss)")
        ax[0, 0].set_xlabel("hub time (s)")
        ax[0, 1].plot(t, rssi, color=viz.ACCENT, lw=0.8)
        ax[0, 1].set_title("RSSI of each packet at the hub")
        ax[0, 1].set_ylabel("dBm")
        if len(rtt):
            ax[1, 0].hist(rtt, bins=50, color=viz.ACCENT, edgecolor="white")
            ax[1, 0].set_title(f"Round-trip time node -> hub -> node (p50 {pct(rtt, 50):.2f} ms)")
            ax[1, 0].set_xlabel("ms")
        if txs:
            ax[1, 1].hist(late, bins=50, color=viz.ACCENT, edgecolor="white")
            ax[1, 1].set_title("Node pacing lateness")
            ax[1, 1].set_xlabel("ms")
        fig.tight_layout()
        path = viz.save_or_show(fig, "7_mode_b", a.figs)
        print(f"chart: {path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
