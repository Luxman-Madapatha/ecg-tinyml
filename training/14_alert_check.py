#!/usr/bin/env python3
"""Section 3, feature 3: alarms on patterns, not on single beats.

The hub raises an alert only for: frequent V (V calls in 60 s >= limit), frequent S (same, outside an
irregular-rhythm stretch), a V run (3+ V in a row), irregular rhythm (feature 1) and a pause (RR > 2 s).
Calls below the confidence floor (feature 2) do not count. This script scores those alerts as events, on the
beats the hub cuts and the INT8 model's outputs:

  python 14_alert_check.py --tune         # choose the V and S limits on DS1, then score DS2 once
  python 14_alert_check.py                # score DS2 with the C defaults (or --v-limit / --s-limit)
  python 14_alert_check.py --verify 233   # run the C code with the model's classes; check C == this script

Ground truth, from the MIT-BIH annotations, with fixed clinical definitions (not tuned):
  frequent V / S : 10 or more annotated V (or S) beats within 60 s; the episode ends below 5
  V run          : 3 or more annotated V beats in a row
  irregular      : the '(AFIB' rhythm annotation
  pause          : more than 2 s between annotated beats
Writes results/alert_check.json.
"""
import argparse
import collections
import importlib
import json
import os
import subprocess

import numpy as np

import common as C

ev = importlib.import_module("06_evaluate")
s3 = importlib.import_module("10_s3_check")
rc = importlib.import_module("12_rhythm_check")
FS = 360
AF_PARAMS = (0.15, 0.60, 20, 32)  # feature 1 (rhythm.c defaults)
FLOOR = 0.50                       # feature 2 (SP_CONF_FLOOR), S and V only
TRUTH_PER_MIN = 10
RING = 128                         # RH_RING in rhythm.h


# ----------------------------------------------------------------------------- the C monitor, in Python
def monitor(d, v_limit, s_limit, vrun=3, pause_s=2.0, vrun_all=False):
    """Port of rh_beat: the AF part via 12_rhythm_check.Rhythm (model class), the rest on confident calls.
    d["sq"] (optional, feature 4): per beat RH_SQ_* bits (1 = beat in bad signal, 2 = bad signal since the last beat)."""
    r = rc.Rhythm(*AF_PARAMS)
    vt, st = collections.deque(maxlen=RING), collections.deque(maxlen=RING)
    streak, vf, sf, out = 0, False, False, []
    sqs = d.get("sq")
    if sqs is None:
        sqs = np.zeros(len(d["n"]), int)
    for n, rr, c, uns, sq in zip(d["n"], d["pre"], d["pred"], d["unsure"], sqs):
        n, rr, c, sq = int(n), float(rr), int(c), int(sq)
        noisy = bool(sq & 1)
        a = -1 if uns or noisy else c
        evs = []
        if rr > pause_s and not sq:
            evs.append("PAUSE")
        streak = streak + 1 if ((c if vrun_all and not noisy else a) == 2) else 0
        if streak == vrun:
            evs.append("VRUN")
        e = r.beat(rr, 2 if noisy else c, skip=bool(sq & 2))
        if e:
            evs.append(e)
        if a == 2:
            vt.append(n)
        if a == 1 and not r.af:
            st.append(n)
        v60 = sum(1 for t in vt if n - t < 60 * FS)
        s60 = sum(1 for t in st if n - t < 60 * FS)
        if not vf and v60 >= v_limit:
            vf = True
            evs.append("VFREQ_START")
        elif vf and 2 * v60 < v_limit:
            vf = False
            evs.append("VFREQ_END")
        if not sf and s60 >= s_limit:
            sf = True
            evs.append("SFREQ_START")
        elif sf and 2 * s60 < s_limit:
            sf = False
            evs.append("SFREQ_END")
        out += [(n, e) for e in evs]
    return out


# ----------------------------------------------------------------------------- data and truth
def load(rec, a, m, offsets):
    log = os.path.join(a.work, f"sim_{rec}.txt")
    if not os.path.exists(log):
        log = s3.run_record(rec, a.work, a.data_dir, [])
    _, xs, ms = s3.parse(log)
    n = np.array([x[0] for x in xs])
    inp = {"beat": np.stack([(x[3].astype(np.float32) + 128) / 255.0 for x in xs])[..., None],
           "rr": np.array([x[2] for x in xs], np.float32)}
    p = m.proba(inp)
    pred = ev.decide(p, offsets)
    conf = p[np.arange(len(p)), pred] / np.maximum(p.sum(1), 1e-9)
    pre = np.array([x[2][0] for x in xs], np.float32)
    pre[0] = 0
    mn = np.array([v[0] for v in ms])
    ml = np.array([v[1] for v in ms])
    return dict(rec=rec, n=n, pred=pred, pre=pre, unsure=np.isin(pred, (1, 2)) & (conf < FLOOR), log=log,
                mn=mn, ml=ml, rhythm_m=rc.rhythm_labels(rec, mn, a.data_dir), hours=(n[-1] - n[0]) / FS / 3600)


def episodes_freq(mn, is_c, start=10 * FS):
    """Truth episodes: >= TRUTH_PER_MIN beats of the class within 60 s; ends below half."""
    eps, on, t0, times = [], False, 0, collections.deque()
    for t, c in zip(mn, is_c):
        if c:
            times.append(t)
        while times and t - times[0] >= 60 * FS:
            times.popleft()
        k = len(times)
        if not on and k >= TRUTH_PER_MIN:
            on, t0 = True, t
        elif on and 2 * k < TRUTH_PER_MIN:
            on = False
            eps.append((t0, t))
    if on:
        eps.append((t0, mn[-1]))
    return [e for e in eps if e[1] >= start]


def truth(d):
    mn, ml = d["mn"], d["ml"]
    ev_ = {"VFREQ": episodes_freq(mn, ml == 2), "SFREQ": episodes_freq(mn, (ml == 1) & (d["rhythm_m"] != "AF"))}
    runs, i = [], 0
    while i < len(ml):
        if ml[i] == 2:
            j = i
            while j + 1 < len(ml) and ml[j + 1] == 2:
                j += 1
            if j - i + 1 >= 3 and mn[i] >= 10 * FS:
                runs.append((mn[i], mn[j]))
            i = j + 1
        else:
            i += 1
    ev_["VRUN"] = runs
    af = d["rhythm_m"] == "AF"
    eps, i = [], 0
    while i < len(af):
        if af[i]:
            j = i
            while j + 1 < len(af) and af[j + 1]:
                j += 1
            if mn[j] - mn[i] >= 30 * FS:  # AF episodes of at least 30 s
                eps.append((mn[i], mn[j]))
            i = j + 1
        else:
            i += 1
    ev_["AF"] = eps
    gaps = np.diff(mn)
    ev_["PAUSE"] = [(mn[k], mn[k + 1]) for k in np.where(gaps > 2.0 * FS)[0] if mn[k] >= 10 * FS]
    return ev_


ALERT = {"VFREQ": "VFREQ_START", "SFREQ": "SFREQ_START", "VRUN": "VRUN", "AF": "AF_START", "PAUSE": "PAUSE"}
STATE = {"VFREQ": "VFREQ_END", "SFREQ": "SFREQ_END", "AF": "AF_END"}  # alerts that stay on until an end event


def intervals(evs, start, end, end_n):
    out, t0 = [], None
    for n, e in evs:
        if e == start and t0 is None:
            t0 = n
        elif e == end and t0 is not None:
            out.append((t0, n))
            t0 = None
    if t0 is not None:
        out.append((t0, end_n))
    return out


SLACK = {"VFREQ": 30 * FS, "SFREQ": 30 * FS, "VRUN": 2 * FS, "AF": 60 * FS, "PAUSE": 1 * FS}


def score(ds, v_limit, s_limit, vrun_all=False):
    res = {k: dict(events=0, caught=0, alerts=0, false=0) for k in ALERT}
    hours, total_alerts = 0.0, 0
    for d in ds:
        evs = monitor(d, v_limit, s_limit, vrun_all=vrun_all)
        tr = truth(d)
        hours += d["hours"]
        end_n = int(d["n"][-1])
        for k, name in ALERT.items():
            al = [n for n, e in evs if e == name and n >= 10 * FS]
            eps = tr[k]
            sl = SLACK[k]
            res[k]["events"] += len(eps)
            if k in STATE:  # caught if the alert is ON at some point of the episode (it may have started earlier)
                on = intervals(evs, name, STATE[k], end_n)
                res[k]["caught"] += sum(1 for a, b in eps if any(s0 <= b + sl and s1 >= a - sl for s0, s1 in on))
            else:
                res[k]["caught"] += sum(1 for a, b in eps if any(a - sl <= t <= b + sl for t in al))
            res[k]["alerts"] += len(al)
            res[k]["false"] += sum(1 for t in al if not any(a - sl <= t <= b + sl for a, b in eps))
            total_alerts += len(al)
    for k, v in res.items():
        v["se"] = v["caught"] / v["events"] if v["events"] else None
        v["false_per_h"] = v["false"] / hours
    beat_alarms = sum(int(np.sum(np.isin(d["pred"], (1, 2, 3)) & (d["n"] >= 10 * FS))) for d in ds)
    return dict(per_type=res, hours=hours, alerts=total_alerts, alerts_per_h=total_alerts / hours,
                false_alerts_per_h=sum(v["false"] for v in res.values()) / hours,
                beat_alarms_per_h=beat_alarms / hours, v_limit=v_limit, s_limit=s_limit, vrun_all=vrun_all)


def show(title, r):
    print(f"\n{title}: V limit {r['v_limit']}/60 s, S limit {r['s_limit']}/60 s, "
          f"V runs count {'every V call' if r['vrun_all'] else 'confident V calls only'}, {r['hours']:.1f} h")
    print("  alert          events  caught   Se     alerts  false  false/h")
    for k, v in r["per_type"].items():
        se = f"{v['se']:.2f}" if v["se"] is not None else "  - "
        print(f"  {k:12s}  {v['events']:6d}  {v['caught']:6d}  {se:>5s}  {v['alerts']:7d}  {v['false']:5d}  {v['false_per_h']:6.2f}")
    print(f"  all alerts: {r['alerts_per_h']:.1f} per hour ({r['false_alerts_per_h']:.1f} false), "
          f"against {r['beat_alarms_per_h']:.0f} single-beat alarms (S/V/F calls) per hour")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tune", action="store_true")
    p.add_argument("--verify", type=int)
    p.add_argument("--v-limit", type=int, default=12)
    p.add_argument("--s-limit", type=int, default=20)
    p.add_argument("--vrun-all", action="store_true", help="V runs count every V call (DS1 chose confident only)")
    p.add_argument("--tflite", default=os.path.join(C.MODELS, "model_int8.tflite"))
    p.add_argument("--data-dir", default=os.path.join(C.DATA, "mitdb"))
    p.add_argument("--work", default=os.path.join(C.DATA, "s3_check"))
    a = p.parse_args()
    m = ev.Model(a.tflite)
    opath = os.path.join(C.RESULTS, "offsets.json")
    offsets = json.load(open(opath))["offsets"] if os.path.exists(opath) else None
    vl, sl, va = a.v_limit, a.s_limit, a.vrun_all

    if a.verify:
        d = load(a.verify, a, m, offsets)
        preds = os.path.join(a.work, f"preds_{a.verify}.txt")
        open(preds, "w").write("\n".join(C.LABELS[c].lower() if u else C.LABELS[c]
                                          for c, u in zip(d["pred"], d["unsure"])) + "\n")
        img = os.path.join(a.work, str(a.verify), "ecg_record.bin")
        out = subprocess.run([s3.build_host(), "--image", img, "--preds", preds, "--v-per-min", str(vl),
                              "--s-per-min", str(sl), "--conf-floor", str(FLOOR), "--vrun-all", str(int(va)), "--sq", "0"],
                             capture_output=True, text=True, check=True).stdout
        keep = set(ALERT.values()) | {"AF_END", "VFREQ_END", "SFREQ_END"}
        c_ev = [(int(l.split(",")[1]), l.split(",")[2]) for l in out.splitlines()
                if l.startswith("W,") and l.split(",")[2] in keep]
        py = [e for e in monitor(d, vl, sl, vrun_all=va) if e[1] in keep]
        print(f"record {a.verify}: C {len(c_ev)} alerts, Python {len(py)}; identical: {c_ev == py}")
        for x, y in list(zip(c_ev, py))[:8]:
            print(f"  C {x}   Python {y}")
        return

    out = {"model": os.path.basename(a.tflite), "date": C.now(), "af": AF_PARAMS, "floor": FLOOR}
    if a.tune:
        print("loading DS1 ...")
        ds1 = [load(r, a, m, offsets) for r in C.DS1]
        best = {}
        for kind, idx in (("VFREQ", 0), ("SFREQ", 1)):
            rows = []
            for lim in (5, 6, 8, 10, 12, 15, 20):
                r = score(ds1, lim if idx == 0 else 10, lim if idx == 1 else 10)["per_type"][kind]
                se = r["se"] or 0
                obj = se - 0.5 * r["false_per_h"]  # an episode caught is worth 2 false alerts per hour
                rows.append((obj, lim, se, r["false_per_h"], r["caught"], r["events"]))
            print(f"{kind} limit on DS1 (objective = Se - 0.5 x false alerts per hour):")
            for row in rows:
                print("  limit %2d   Se %.2f   false/h %.2f   (%d of %d episodes)" % row[1:])
            best[kind] = max(rows, key=lambda x: (x[0], x[1]))[1]  # ties: the higher limit
        vl, sl = best["VFREQ"], best["SFREQ"]
        print("V runs on DS1 (same objective):")
        vr = {}
        for va_ in (False, True):
            r = score(ds1, vl, sl, va_)["per_type"]["VRUN"]
            vr[va_] = (r["se"] or 0) - 0.5 * r["false_per_h"]
            print(f"  {'every V call  ' if va_ else 'confident only'}   Se {r['se'] or 0:.2f}   false/h {r['false_per_h']:.2f}"
                  f"   ({r['caught']} of {r['events']} runs)")
        va = vr[True] >= vr[False]
        r1 = score(ds1, vl, sl, va)
        show("DS1 (tuning set)", r1)
        out["ds1"] = r1
    print("\nloading DS2 ...")
    ds2 = [load(r, a, m, offsets) for r in C.DS2]
    r2 = score(ds2, vl, sl, va)
    show("DS2 (test)", r2)
    out["ds2"] = r2
    json.dump(out, open(os.path.join(C.RESULTS, "alert_check.json"), "w"), indent=1, default=float)
    print(f"\nwrote {os.path.join(C.RESULTS, 'alert_check.json')}")
    print(f"on the hub: rhythm.c rh_default_config -> v_per_min {vl}, s_per_min {sl}, vrun_all {str(va).lower()}")


if __name__ == "__main__":
    main()
