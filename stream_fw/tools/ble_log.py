#!/usr/bin/env python3
"""Feature 5: log the hub's status packets on the PC, and check them against the hub's serial log.

Hotspot build (default): join the hub's Wi-Fi "ECG-hub" first, then
  python ble_log.py --poll http://192.168.4.1 --seconds 300 --out out_log.txt     (no extra package; what the page does)
  python ble_log.py --ws ws://192.168.4.1/ws --seconds 300 --out out_log.txt      (pip install websockets)
Bluetooth build:
  pip install bleak
  python ble_log.py --seconds 300 --out out_log.txt                 # connect to "ECG-hub", log every packet
Either:
  python ble_log.py --compare out_log.txt --serial hub_log.txt      # every alert / beat on serial also came over?

Run serial_log.py (or idf.py monitor > file) on the hub at the same time. Lines in ble_log.txt are
"<pc_time>|<line>", like serial_log.py, with the same text as the serial lines (W, C) plus S1 status lines,
so the two logs line up by stream sample number n. If the serial log has PC times too, --compare also gives
the delay from the serial line to the BLE packet for each alert.
"""
import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ble_proto as B  # noqa: E402


async def run(a):
    from bleak import BleakClient, BleakScanner
    print(f"scanning for '{a.name}' ...")
    dev = await BleakScanner.find_device_by_filter(lambda d, ad: (d.name or "").startswith(a.name) or
                                                   B.SVC_UUID in [u.lower() for u in ad.service_uuids], timeout=20)
    if not dev:
        sys.exit(f"no device named {a.name} (is the hub on, and not connected to the web page?)")
    out = open(a.out, "w", buffering=1)
    counts = dict(status=0, alert=0, beat=0)

    def handler(kind):
        def h(_, data):
            t = time.time()
            counts[kind] += 1
            if kind == "status":
                line = B.s_line(B.status(data))
            elif kind == "alert":
                line = B.w_line(B.alert(data))
                print(f"{time.strftime('%H:%M:%S')}  {line}")
            else:
                line = B.c_line(B.beat(data))
            out.write(f"{t:.3f}|{line}\n")
        return h

    async with BleakClient(dev) as c:
        print(f"connected to {dev.name} ({dev.address}); logging {a.seconds} s to {a.out}")
        for kind, uuid in (("status", B.STATUS_UUID), ("alert", B.ALERT_UUID), ("beat", B.BEAT_UUID)):
            await c.start_notify(uuid, handler(kind))
        t0 = time.time()
        while time.time() - t0 < a.seconds and c.is_connected:
            await asyncio.sleep(5)
            print(f"  {time.time() - t0:5.0f} s: status {counts['status']}, alerts {counts['alert']}, "
                  f"beats {counts['beat']}")
    out.close()
    rate = counts["status"] / max(a.seconds, 1)
    print(f"done: {counts}; status packets per second {rate:.2f} (hub sends 1)")


async def run_ws(a):
    import websockets
    out = open(a.out, "w", buffering=1)
    counts = dict(status=0, alert=0, beat=0)
    kinds = {ord("S"): "status", ord("A"): "alert", ord("B"): "beat"}
    print(f"connecting to {a.ws} (join the hub's Wi-Fi first) ...")
    t0 = time.time()
    replay = True
    async with websockets.connect(a.ws) as w:
        print(f"connected; logging {a.seconds} s to {a.out}")
        t_print = t0
        while time.time() - t0 < a.seconds:
            try:
                msg = await asyncio.wait_for(w.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            t = time.time()
            if isinstance(msg, str) or not msg:
                continue
            kind = kinds.get(msg[0])
            if not kind:
                continue
            data = msg[1:]
            if replay and t - t0 < 0.5:  # the hub first replays its recent history: not live, not timed
                tag = "#replay "
            else:
                replay, tag = False, ""
            counts[kind] += 1
            if kind == "status":
                line = B.s_line(B.status(data))
            elif kind == "alert":
                line = B.w_line(B.alert(data))
                print(f"{time.strftime('%H:%M:%S')}  {tag}{line}")
            else:
                line = B.c_line(B.beat(data))
            if not tag:
                out.write(f"{t:.3f}|{line}\n")
            if t - t_print >= 5:
                t_print = t
                print(f"  {t - t0:5.0f} s: status {counts['status']}, alerts {counts['alert']}, beats {counts['beat']}")
    out.close()
    print(f"done: {counts}")


def run_poll(a):
    """The page's way: GET /poll?s=<seq> once a second (standard library only)."""
    import struct
    import urllib.request
    out = open(a.out, "w", buffering=1)
    counts = dict(status=0, alert=0, beat=0, polls=0, errors=0)
    lens = {ord("S"): ("status", 20), ord("A"): ("alert", 12), ord("B"): ("beat", 10)}
    seq, t0, t_print = 0, time.time(), time.time()
    print(f"polling {a.poll}/poll once a second for {a.seconds} s (join the hub's Wi-Fi first)")
    while time.time() - t0 < a.seconds:
        t_req = time.time()
        try:
            body = urllib.request.urlopen(f"{a.poll}/poll?s={seq}", timeout=3).read()
        except Exception as e:  # noqa: BLE001
            counts["errors"] += 1
            print(f"  poll error: {e}")
            time.sleep(2)
            continue
        t = time.time()
        counts["polls"] += 1
        now = struct.unpack("<I", body[:4])[0]
        first = seq == 0
        k = 4
        while k < len(body):
            kind, n = lens.get(body[k], (None, 0))
            if not kind or k + 1 + n > len(body):
                break
            data = body[k + 1:k + 1 + n]
            k += 1 + n
            if first:  # the answer to s=0 is recent history, not live: not timed
                continue
            counts[kind] += 1
            line = B.s_line(B.status(data)) if kind == "status" else B.w_line(B.alert(data)) if kind == "alert" \
                else B.c_line(B.beat(data))
            if kind == "alert":
                print(f"{time.strftime('%H:%M:%S')}  {line}")
            out.write(f"{t:.3f}|{line}\n")
        seq = now
        if t - t_print >= 5:
            t_print = t
            print(f"  {t - t0:5.0f} s: polls {counts['polls']}, status {counts['status']}, alerts {counts['alert']}, "
                  f"beats {counts['beat']}, errors {counts['errors']}")
        time.sleep(max(0.0, 1.0 - (time.time() - t_req)))
    out.close()
    print(f"done: {counts}")


def read(path):
    """{(kind, n): (pc_time or None, line)} for W, C lines (and S1 for BLE logs)."""
    d = {}
    for raw in open(path, errors="replace"):
        raw = raw.strip()
        t = None
        if "|" in raw[:24]:
            ts, raw = raw.split("|", 1)
            try:
                t = float(ts)
            except ValueError:
                t = None
        p = raw.split(",")
        if p[0] in ("W", "C", "S1") and len(p) > 2:
            try:
                d[(p[0], int(p[1]))] = (t, raw)
            except ValueError:
                pass
    return d


def compare(ble_path, serial_path):
    b, s = read(ble_path), read(serial_path)
    nb = [k[1] for k in b if k[0] != "S1"]
    if not nb:
        sys.exit("no alert / beat packets in the log")
    lo, hi = min(nb), max(nb)
    print(f"PC log covers stream samples {lo} .. {hi} ({(hi - lo) / 360:.0f} s)")
    for kind, name in (("W", "alerts"), ("C", "beats")):
        keys = [k for k in s if k[0] == kind and lo <= k[1] <= hi]
        got = [k for k in keys if k in b]
        same = [k for k in got if b[k][1] == s[k][1]]
        print(f"  {name}: {len(keys)} on serial, {len(got)} also received ({100 * len(got) / max(len(keys), 1):.1f} %), "
              f"{len(same)} with identical content")
        for k in [k for k in keys if k not in b][:5]:
            print(f"    missing: {s[k][1]}")
        if kind == "W":
            d = [b[k][0] - s[k][0] for k in got if b[k][0] and s[k][0]]
            if d:
                d.sort()
                print(f"    delay serial line -> packet on the PC: median {1000 * d[len(d) // 2]:.0f} ms, max {1000 * d[-1]:.0f} ms "
                      f"(both logs on the same PC clock)")
    st = sorted(k[1] for k in b if k[0] == "S1")
    gaps = [y - x for x, y in zip(st, st[1:])]
    print(f"  status packets: {len(st)}, gaps over 2 s of stream: {sum(g > 720 for g in gaps)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="ECG-hub")
    ap.add_argument("--ws", help="hotspot build: WebSocket URL, e.g. ws://192.168.4.1/ws")
    ap.add_argument("--poll", help="hotspot build: hub address for /poll, e.g. http://192.168.4.1")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--out", default="ble_log.txt")
    ap.add_argument("--compare", help="a BLE log from this script")
    ap.add_argument("--serial", help="the hub's serial log of the same time")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare, a.serial or sys.exit("--serial needed"))
    elif a.poll:
        run_poll(a)
    elif a.ws:
        asyncio.run(run_ws(a))
    else:
        asyncio.run(run(a))


if __name__ == "__main__":
    main()
