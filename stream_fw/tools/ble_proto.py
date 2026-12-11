#!/usr/bin/env python3
"""Feature 5: decode the hub's Bluetooth LE packets (format: components/ecg_stream/ble_proto.h).

Used by ble_log.py (the PC logger) and to check the C packer against the serial lines:

  host_stream --image ecg_record.bin --demo-classifier --ble > sim_ble.txt
  python ble_proto.py --check sim_ble.txt     # every W line has the same alert packet, every C line the same beat packet
"""
import argparse
import struct
import sys

VERSION = 1
SVC_UUID = "6e4b0001-7a2c-4c8e-9b1d-ec6a11b0f001"
STATUS_UUID = "6e4b0002-7a2c-4c8e-9b1d-ec6a11b0f001"
ALERT_UUID = "6e4b0003-7a2c-4c8e-9b1d-ec6a11b0f001"
BEAT_UUID = "6e4b0004-7a2c-4c8e-9b1d-ec6a11b0f001"
EVENTS = ["none", "AF_START", "AF_END", "BRADY_START", "BRADY_END", "TACHY_START", "TACHY_END", "PAUSE", "VRUN",
          "VFREQ_START", "VFREQ_END", "SFREQ_START", "SFREQ_END", "SQ_START", "SQ_END", "PATIENT"]  # rhythm.h RH_EV_*
CLASSES = "NSVFQ"
FLAG = "-?~"                    # ok, below the confidence floor, bad signal
RHYTHM = [(1, "A"), (2, "B"), (4, "T"), (8, "V"), (16, "S")]  # rhythm.h state bits, as on the H line
SQ = "LFCNAB"                   # sqi.h reason bits, as on the H line
FS = 360


def letters(bits, table):
    s = "".join(ch for b, ch in table if bits & b)
    return s or "-"


def sq_letters(bits):
    return letters(bits, [(1 << i, ch) for i, ch in enumerate(SQ)])


def status(b):
    if len(b) < 20 or b[0] != VERSION:
        raise ValueError(f"status packet: {len(b)} B, version {b[0] if b else None}")
    ver, flags, hr, rh, sq, v60, s60, nr, pd, last, n, beats, alerts = struct.unpack("<BBHBBBBHBBIHH", bytes(b[:20]))
    cls = last & 7
    return dict(flags=flags, sq_bad=bool(flags & 1), live=bool(flags & 2), model=bool(flags & 4), gate=bool(flags & 8),
                hr=hr / 10, rhythm=letters(rh, RHYTHM), rhythm_bits=rh, sq=sq_letters(sq), sq_bits=sq, v60=v60,
                s60=s60, nrmssd=nr / 1000, pdiff=pd / 100, last_cls=CLASSES[cls] if cls < 5 else "-",
                last_flag=FLAG[(last >> 3) & 3] if (last >> 3) & 3 < 3 else "-", n=n, t_s=n / FS, beats=beats,
                alerts=alerts)


def alert(b):
    if len(b) < 12 or b[0] != VERSION:
        raise ValueError(f"alert packet: {len(b)} B")
    ver, ev, sq, rh, n, val = struct.unpack("<BBBBIi", bytes(b[:12]))
    name = EVENTS[ev] if ev < len(EVENTS) else f"EV{ev}"
    return dict(event=name, sq=sq_letters(sq), rhythm=letters(rh, RHYTHM), n=n, t_s=n / FS, value=val / 100)


def beat(b):
    if len(b) < 10 or b[0] != VERSION:
        raise ValueError(f"beat packet: {len(b)} B")
    ver, cls, flag, conf, n, rr = struct.unpack("<BBBBIH", bytes(b[:10]))
    f, rf = flag & 3, (flag >> 4) & 7
    return dict(cls=CLASSES[cls] if cls < 5 else "-", flag=FLAG[f] if f < 3 else "-", conf=conf / 100, n=n,
                t_s=n / FS, rr_ms=rr, rf=CLASSES[rf] if rf < 5 else "-")


def models(b):
    """The three models (hotspot page only): shadow forest, learned rhythm model, CNN."""
    if len(b) < 16 or b[0] != VERSION:
        raise ValueError(f"models packet: {len(b)} B")
    ver, fl, trees, p, agree, conf, alarms, beats, n = struct.unpack("<BBBBHHHHI", bytes(b[:16]))
    return dict(shadow_on=bool(fl & 1), rf=bool(fl & 2), af_ml_on=bool(fl & 4), af_ml=bool(fl & 8), cnn=bool(fl & 16),
                rule_irr=bool(fl & 32), ml_valid=bool(fl & 64), rf_trees=trees, af_p=p / 255, agree=agree / 1000,
                alarms_confirmed=conf / 1000, cnn_alarms=alarms, rf_beats=beats, n=n, t_s=n / FS)


# the same text as the hub's serial lines, so a BLE log and a serial log can be compared line by line
def w_line(a):
    v = a["sq"] if a["event"].startswith("SQ_") else f"{a['value']:.2f}"
    return f"W,{a['n']},{a['event']},{v}"


def c_line(b):
    return f"C,{b['n']},{b['cls']},{b['conf']:.2f},{b['rr_ms']},{b['flag']}"


def s_line(s):
    return (f"S1,{s['n']},{s['hr']:.1f},{s['rhythm']},{s['nrmssd']:.3f},{s['pdiff']:.2f},{s['v60']},{s['s60']},{s['sq']},"
            f"last={s['last_cls']}{s['last_flag']},beats={s['beats']},alerts={s['alerts']},"
            f"{'live' if s['live'] else 'no-stream'}")


def check(path):
    """host_stream --ble log: each BLE,A / BLE,B packet must decode to the W / C line printed just before it."""
    prev, n_ok, bad, statuses, mods, k_rf, rf_ok, rf_bad = None, 0, [], [], [], None, 0, 0
    for line in open(path, errors="replace"):
        line = line.strip()
        p = line.split(",")
        if p[0] == "BLE" and len(p) == 3:
            raw = bytes.fromhex(p[2])
            if p[1] == "S":
                statuses.append(status(raw))
                continue
            if p[1] == "M":
                mods.append(models(raw))
                continue
            if p[1] == "B" and k_rf is not None:  # the shadow model's class rides in the beat packet
                if beat(raw)["rf"] == k_rf:
                    rf_ok += 1
                else:
                    rf_bad += 1
                k_rf = None
            got = w_line(alert(raw)) if p[1] == "A" else c_line(beat(raw))
            want = prev
            if got == want:
                n_ok += 1
            else:
                bad.append((want, got))
        elif p[0] in ("W", "C"):
            prev = line
        elif p[0] == "K" and len(p) >= 4:
            k_rf = p[3]
    st_ok = all(b["n"] - a["n"] == FS for a, b in zip(statuses[1:], statuses[2:]))  # the first comes after 1 frame
    print(f"{path}: {n_ok} alert / beat packets equal their serial line, {len(bad)} differ; "
          f"{len(statuses)} status packets, one per second of stream: {st_ok}")
    for w, g in bad[:5]:
        print(f"  serial {w}\n  BLE    {g}")
    if statuses:
        print("  last status: " + s_line(statuses[-1]))
    if mods:
        m = mods[-1]
        print(f"  {len(mods)} models packets; last: CNN {'on' if m['cnn'] else 'off'}, shadow {'on' if m['shadow_on'] else 'off'} "
              f"({m['rf_trees']} trees, agree {100 * m['agree']:.1f} %, alarms confirmed {100 * m['alarms_confirmed']:.1f} %), "
              f"rhythm {'learned' if m['af_ml_on'] else 'rule'} (AF p {m['af_p']:.2f}, rule says {'irregular' if m['rule_irr'] else 'regular'})")
    if rf_ok or rf_bad:
        print(f"  shadow class in the beat packets: {rf_ok} equal the K line, {rf_bad} differ")
        bad += [("K", "B")] * rf_bad
    return not bad and st_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", help="a host_stream --ble log")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check(a.check) else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
