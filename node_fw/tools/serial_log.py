#!/usr/bin/env python3
"""Record the serial output of the node and/or the hub to text files, with a PC timestamp per line.

  python serial_log.py --node COM5 --hub COM7                   # until Ctrl+C
  python serial_log.py --node COM5 --hub COM7 --duration 600    # 10-minute pass check
  python serial_log.py --node COM5 --hub COM7 --select 1        # start with preset 1 on the node
  python serial_log.py --node COM9 --hub COM7 --keys-hub w       # Mode C: S3 also streams raw ADC samples

Writes node_log.txt and hub_log.txt (each line: "<pc_unix_time>|<device line>"), and prints the
STAT / EVT lines live so you can watch progress. Close idf.py monitor first: a port can only be
open in one program. Needs: pip install pyserial
"""
import argparse
import sys
import threading
import time

try:
    import serial
except ImportError:
    sys.exit("pip install pyserial")


def reader(name, port, baud, out_path, stop, select=None, reset=True, keys=""):
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, baud, 0.2
    ser.dtr = False
    ser.rts = False
    ser.open()
    if reset:  # pulse EN so the board starts fresh and seq begins at 0
        ser.rts = True
        time.sleep(0.1)
        ser.rts = False
    if select is not None or keys:
        time.sleep(2.5)  # let it boot
        if select is not None:
            ser.write(str(select).encode())
        for k in keys:
            ser.write(k.encode())
            time.sleep(0.1)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        buf = b""
        while not stop.is_set():
            buf += ser.read(4096)
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                f.write(f"{time.time():.6f}|{line}\n")
                n += 1
                if line.startswith(("STAT", "EVT", "BAD", "LO")) or "E (" in line:
                    print(f"[{name}] {line}", flush=True)
    ser.close()
    print(f"[{name}] {n} lines -> {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--node", help="serial port of the node (e.g. COM5 or /dev/ttyUSB0)")
    p.add_argument("--hub", help="serial port of the hub")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--duration", type=float, default=0, help="seconds, 0 = until Ctrl+C")
    p.add_argument("--select", type=int, help="preset number to select on the node after boot")
    p.add_argument("--no-reset", action="store_true", help="don't reset the boards when the port opens")
    p.add_argument("--keys-node", default="", help="keys to send to the node after boot, e.g. f")
    p.add_argument("--keys-hub", default="", help="keys to send to the hub after boot, e.g. w (Mode C raw stream)")
    p.add_argument("--prefix", default="", help="prefix for the log file names, e.g. run1_")
    a = p.parse_args()
    if not (a.node or a.hub):
        p.error("give --node and/or --hub")

    stop = threading.Event()
    threads = []
    # start the hub first so it is listening before the node's first beat
    for name, port, sel, keys in (("hub", a.hub, None, a.keys_hub), ("node", a.node, a.select, a.keys_node)):
        if port:
            t = threading.Thread(target=reader, args=(name, port, a.baud, f"{a.prefix}{name}_log.txt", stop, sel,
                                                      not a.no_reset, keys), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(1.0)
    t0 = time.time()
    try:
        while not a.duration or time.time() - t0 < a.duration:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    stop.set()
    for t in threads:
        t.join(timeout=3)


if __name__ == "__main__":
    main()
