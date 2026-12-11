"""Charts that show what each generator component is doing.

    plot_pipeline(trace)        sources.py   raw ECG -> filter -> resample -> beat windows
    plot_beats(beats)           sources.py   overlay of beats per AAMI class (section 2.1 pass check)
    plot_noise_sweep(trace)     sources.py   one stretch of ECG at several SNRs, before and after filtering
    plot_packet(beats, i)       packet.py    the 204-byte layout and the int8 quantization error
    plot_tx_log(csv)            ecg_gen.py   heart rate, pacing accuracy and fault events over a run
    plot_rx_log(csv, tx_csv)    rx_check.py  arrivals, gaps, jitter and send-to-receive latency
    LiveDashboard               rx_check.py  the same, updating while packets arrive

Every function returns a matplotlib Figure. Use save_or_show() to write a PNG and/or open a window.
"""
from __future__ import annotations

import csv
import os
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import signal as sps

import packet as P
import sources as S

# Categorical slots 1-5 of the reference palette, in fixed order: one colour per AAMI class.
CLASS_COLORS = {"N": "#257de0", "S": "#f47230", "V": "#00b894", "F": "#f2a600", "Q": "#ee7fac"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
ACCENT = CLASS_COLORS["N"]      # single-series charts
SECOND = CLASS_COLORS["S"]      # the "after" series when two are compared
CRITICAL = "#d03b3b"            # problems: drops, gaps, late packets

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "legend.frameon": False, "legend.fontsize": 8,
    "figure.titlesize": 13, "figure.titleweight": "bold",
})


def save_or_show(fig, name: str, out_dir: Optional[str] = None, show: bool = False) -> Optional[str]:
    path = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{name}.png")
        fig.savefig(path, dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path


def _label(i) -> str:
    return P.LABEL_NAMES[int(i)]


# ---------------------------------------------------------------- sources.py

def plot_pipeline(trace: dict, seconds: float = 8.0, start_s: Optional[float] = None):
    """Five views of one record going through sources._pipeline."""
    fs = trace["fs_raw"]
    raw_c, raw_in, y = trace["raw_clean"], trace["raw_in"], trace["y125"]
    beats: S.BeatSet = trace["beats"]
    r_raw = trace["r_raw"]
    sym = trace["symbols"]
    if start_s is None:  # start at the first non-N beat if there is one, so the plot is interesting
        abn = [r for r, s in zip(r_raw, sym) if s in S.AAMI and S.AAMI[s] != 0]
        start_s = max(0.0, abn[0] / fs - 2.0) if abn else 1.0
    t_lo, t_hi = start_s, start_s + seconds

    fig = plt.figure(figsize=(13, 13))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1, 1, 1, 1.1], hspace=0.55, wspace=0.22,
                  top=0.93, bottom=0.04)
    fig.suptitle(f"sources.py pipeline - record {trace['record']}  "
                 f"(window={trace['window']}, noise={trace['noise_stage'] or 'off'})", x=0.01, ha="left")

    # 1. raw input with annotations
    ax = fig.add_subplot(gs[0, :])
    i0, i1 = int(t_lo * fs), int(t_hi * fs)
    t = np.arange(i0, i1) / fs
    if trace["noise_stage"] == "pre":
        ax.plot(t, raw_in[i0:i1], color=INK_2, lw=0.7, label="with added noise")
    ax.plot(t, raw_c[i0:i1], color=ACCENT, lw=1.0, label="raw ECG")
    for r, s in zip(r_raw, sym):
        if i0 <= r < i1 and s in S.AAMI:
            c = CLASS_COLORS[_label(S.AAMI[s])]
            ax.annotate(s, (r / fs, raw_c[r]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
            ax.plot(r / fs, raw_c[r], "o", ms=5, color=c, mec="white", mew=1)
    ax.margins(y=0.18)
    ax.set_title(f"1  Raw input at {fs:.0f} Hz, with cardiologist beat labels", pad=12)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mV")
    ax.legend(loc="upper right")

    # 2a. spectrum before / after
    ax = fig.add_subplot(gs[1, 0])
    f1, p1 = sps.welch(raw_in, fs=fs, nperseg=min(4096, len(raw_in)))
    f2, p2 = sps.welch(y, fs=S.FS_OUT, nperseg=min(2048, len(y)))
    ax.semilogy(f1, p1, color=INK_2, lw=0.9, label=f"input ({fs:.0f} Hz)")
    ax.semilogy(f2, p2, color=ACCENT, lw=1.2, label="after filter + resample (125 Hz)")
    ax.axvspan(0.5, 40, color=ACCENT, alpha=0.06)
    ax.set_xlim(0, 80)
    ax.set_title("2  Power spectrum: what the filter removes")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power")
    ax.legend(loc="upper right")

    # 2b. filter response
    ax = fig.add_subplot(gs[1, 1])
    sos = sps.butter(3, [0.5, 40.0], btype="band", fs=fs, output="sos")
    w, h = sps.sosfreqz(sos, worN=8192, fs=fs)
    mag = np.abs(h) ** 2  # filtfilt runs the filter twice
    if trace["notch_hz"]:
        b, a = sps.iirnotch(trace["notch_hz"], 30.0, fs)
        mag = mag * np.abs(sps.freqz(b, a, worN=w, fs=fs)[1]) ** 2
    ax.plot(w, 20 * np.log10(np.maximum(mag, 1e-6)), color=ACCENT)
    for f, txt in ((0.5, "0.5 Hz"), (40, "40 Hz"), (62.5, "125 Hz Nyquist")):
        ax.axvline(f, color=INK_2, lw=0.6, ls="--")
        ax.text(f + 0.8, -55, txt, fontsize=8, color=INK_2)
    ax.set_xlim(0, 80)
    ax.set_ylim(-60, 5)
    ax.set_title("3  Band-pass response (zero-phase filtfilt)")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("gain (dB)")

    # 3. filtered 125 Hz with beat windows
    ax = fig.add_subplot(gs[2, :])
    j0, j1 = int(t_lo * S.FS_OUT), int(t_hi * S.FS_OUT)
    ty = np.arange(j0, j1) / S.FS_OUT
    ax.plot(ty, y[j0:j1], color=INK, lw=1.0)
    r_beats = [r for r, s in zip(r_raw, sym) if s in S.AAMI]
    shown = set()
    for k in range(len(beats)):
        r125 = round(r_beats[beats.beat_idx[k]] * S.FS_OUT / fs)
        start = r125 if trace["window"] == "kaggle" else r125 - 62
        n = int(beats.n_valid[k])
        if start + n < j0 or start > j1:
            continue
        lab = _label(beats.label[k])
        ax.axvspan(start / S.FS_OUT, (start + n) / S.FS_OUT, ymin=0.02 + 0.06 * (k % 2), ymax=0.07 + 0.06 * (k % 2),
                   color=CLASS_COLORS[lab], alpha=0.9, lw=0, label=None if lab in shown else f"window, class {lab}")
        shown.add(lab)
    seg_y = y[j0:j1]
    lo_y, hi_y = seg_y.min(), seg_y.max()
    ax.set_ylim(lo_y - 0.22 * (hi_y - lo_y), hi_y + 0.08 * (hi_y - lo_y))
    ax.set_xlim(t_lo, t_hi)
    ax.set_title("4  Filtered and resampled to 125 Hz; bars show each beat's 187-sample window (alternating rows)")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", ncol=5)

    # 4a. one beat cut out
    ax = fig.add_subplot(gs[3, 0])
    in_view = [k for k in range(len(beats)) if t_lo <= r_beats[beats.beat_idx[k]] / fs < t_hi]
    k = next((k for k in in_view if beats.label[k] != 0), in_view[0] if in_view else 0)
    n = int(beats.n_valid[k])
    lab = _label(beats.label[k])
    ax.plot(np.arange(n), beats.samples[k, :n], color=CLASS_COLORS[lab], lw=1.6, label=f"beat {beats.beat_idx[k]} ({lab})")
    ax.plot(np.arange(n - 1, S.N_SAMPLES), beats.samples[k, n - 1:], color=INK_2, lw=1.0, ls=":", label="zero padding")
    ax.axvspan(n, S.N_SAMPLES, color=GRID, alpha=0.5, lw=0)
    ax.set_xlim(0, S.N_SAMPLES)
    ax.set_title(f"5  One beat as sent: min-max 0..1, {n} real samples + {S.N_SAMPLES - n} padding")
    ax.set_xlabel("sample (125 Hz)")
    ax.legend(loc="upper right")

    # 4b. RR tachogram
    ax = fig.add_subplot(gs[3, 1])
    tb = np.array([r_beats[b] / fs for b in beats.beat_idx])
    rr = beats.rr_prev_ms
    ok = rr > 0
    ax.plot(tb[ok], rr[ok], color=GRID, lw=0.8, zorder=1)
    for i, name in enumerate(P.LABEL_NAMES):
        m = ok & (beats.label == i)
        if m.any():
            ax.scatter(tb[m], rr[m], s=10 if i == 0 else 18, color=CLASS_COLORS[name], lw=0,
                       label=f"{name} ({m.sum()})", zorder=2 + (i != 0))
    ax.set_title("6  RR interval sent with each beat (rr_ms)")
    ax.set_xlabel("time in record (s)")
    ax.set_ylabel("RR (ms)")
    ax.legend(loc="upper right", ncol=5, markerscale=1.5)
    return fig


def plot_beats(beats: S.BeatSet, per_class: int = 30, seed: int = 0, title: str = ""):
    """Small multiples, one per class: random beats thin, mean thick. The section 2.1 pass check."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(beats.label, minlength=5)
    present = [i for i in range(5) if counts[i]]
    fig, axes = plt.subplots(1, len(present) + 1, figsize=(3.0 * (len(present) + 1), 3.2),
                             gridspec_kw={"width_ratios": [3] * len(present) + [2]})
    axes = np.atleast_1d(axes)
    fig.suptitle(title or f"Beats per AAMI class ({len(beats)} total)", x=0.01, ha="left")
    for ax, i in zip(axes, present):
        idx = np.flatnonzero(beats.label == i)
        pick = rng.choice(idx, size=min(per_class, len(idx)), replace=False)
        c = CLASS_COLORS[_label(i)]
        for k in pick:
            ax.plot(beats.samples[k], color=c, lw=0.6, alpha=0.35)
        ax.plot(beats.samples[idx].mean(0), color=INK, lw=1.6, label="mean")
        ax.set_title(f"{_label(i)}   {counts[i]} beats")
        ax.set_xlim(0, S.N_SAMPLES)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("sample")
    axes[0].legend(loc="upper right")
    ax = axes[-1]
    names = [_label(i) for i in present]
    ax.barh(names[::-1], counts[present][::-1], color=[CLASS_COLORS[n] for n in names[::-1]], height=0.6)
    for yi, v in enumerate(counts[present][::-1]):
        ax.text(v, yi, f" {v}", va="center", fontsize=8, color=INK)
    ax.set_title("Count")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.25)
    fig.tight_layout()
    return fig


def plot_noise_sweep(trace: dict, kinds=("bw", "emg"), snrs=(24, 12, 6, 0), seconds: float = 3.0, seed: int = 0):
    """Same stretch of clean ECG with noise added at each SNR: raw (left) and what the hub receives (right)."""
    fs = trace["fs_raw"]
    raw = trace["raw_clean"]
    r_raw, sym = trace["r_raw"], trace["symbols"]
    start = int(r_raw[len(r_raw) // 2] - 0.3 * fs)
    n = int(seconds * fs)
    fig, axes = plt.subplots(len(snrs), 2, figsize=(13, 2.0 * len(snrs)), sharex="col",
                             gridspec_kw={"width_ratios": [2.2, 1]})
    fig.suptitle(f"Noise {'+'.join(kinds)} at different SNRs (added before the band-pass)", x=0.01, ha="left")
    for row, snr in enumerate(snrs):
        noisy = S.noise_adder(list(kinds), snr, seed)(raw, fs)
        y = S.preprocess(noisy, fs, trace["notch_hz"])
        beats, _ = S.segment(y, r_raw, sym, trace["record"], fs, trace["window"])
        t = np.arange(n) / fs
        ax = axes[row, 0]
        ax.plot(t, noisy[start:start + n], color=INK_2, lw=0.6)
        ax.plot(t, raw[start:start + n], color=ACCENT, lw=1.0)
        ax.set_ylabel(f"{snr} dB", rotation=0, ha="right", va="center", fontsize=10, color=INK)
        ax = axes[row, 1]
        k = len(beats) // 2
        ax.plot(trace["beats"].samples[k], color=ACCENT, lw=1.0, label="clean")
        ax.plot(beats.samples[k], color=SECOND, lw=1.0, label="noisy")
        ax.set_xlim(0, S.N_SAMPLES)
    axes[0, 0].set_title("raw signal: clean (blue) vs noisy (gray)")
    axes[0, 1].set_title("beat sent to the hub")
    axes[0, 1].legend(loc="upper right")
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("sample")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- packet.py

def plot_packet(beats: S.BeatSet, i: int = 0, scale: float = P.DEFAULT_Q_SCALE, zp: int = P.DEFAULT_Q_ZP,
                seq: int = 0):
    """Byte layout of one packet, and how much int8 quantization changes the beat."""
    x = beats.samples[i]
    rr = float(beats.rr_prev_ms[i])
    data = P.pack(seq, beats.record[i], beats.beat_idx[i], beats.label[i], rr, x, P.FMT_INT8, scale, zp)
    pkt = P.unpack(data)
    xq = pkt.as_float(scale, zp)

    fig = plt.figure(figsize=(13, 7.5))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.55, 1, 1], hspace=0.6, wspace=0.2,
                  width_ratios=[1.6, 1], top=0.88)
    fig.suptitle(f"packet.py - one beat as a {len(data)}-byte UDP packet", x=0.01, ha="left")

    ax = fig.add_subplot(gs[0, 1])
    ax.barh(0, 17, color=CLASS_COLORS["N"], height=0.6, edgecolor="white", lw=2)
    ax.barh(0, P.N_SAMPLES, left=17, height=0.6, color=CLASS_COLORS[_label(pkt.label)], edgecolor="white", lw=2)
    ax.text(8.5, 0.5, "header", ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(17 + P.N_SAMPLES / 2, 0, "187 samples", ha="center", va="center", fontsize=8, color="white")
    ax.set_xlim(0, len(data))
    ax.set_ylim(-0.8, 1.2)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xticks([0, 17, len(data)])
    ax.set_xlabel("byte")
    ax.set_title("Whole packet")

    ax = fig.add_subplot(gs[0, 0])
    fields = [("magic", 2, f"0x{P.MAGIC:04X}"), ("ver", 1, str(P.VERSION)), ("seq", 4, str(pkt.seq)),
              ("record", 2, str(pkt.record)), ("beat", 4, str(pkt.beat)), ("label", 1, _label(pkt.label)),
              ("rr_ms", 2, str(pkt.rr_ms)), ("fmt", 1, "int8")]
    off = 0
    for k, (name, size, val) in enumerate(fields):
        ax.barh(0, size, left=off, height=0.6, color=CLASS_COLORS["N"] if k % 2 == 0 else "#84b9f3",
                edgecolor="white", lw=2)
        ax.text(off + size / 2, 0.55, name, ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(off + size / 2, -0.55, val, ha="center", va="top", fontsize=8, color=INK_2)
        off += size
    ax.set_xlim(0, 17)
    ax.set_ylim(-1.3, 1.3)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xticks(np.cumsum([0] + [f[1] for f in fields]))
    ax.set_xlabel("byte offset (samples follow at 17-203)")
    ax.set_title("17-byte header, field by field (little-endian; value below)")

    ax = fig.add_subplot(gs[1, :])
    ax.plot(x, color=ACCENT, lw=1.6, label="float 0..1 (before)")
    ax.step(np.arange(len(xq)), xq, where="mid", color=SECOND, lw=0.9, label="int8 decoded (after)")
    ax.set_xlim(0, P.N_SAMPLES)
    ax.set_title(f"Quantization: q = round(x / {scale:.5f}) + ({zp})")
    ax.set_xlabel("sample")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[2, 0])
    err = (xq - x) / scale
    ax.bar(np.arange(len(err)), err, color=ACCENT, width=0.8)
    ax.axhline(0.5, color=INK_2, ls="--", lw=0.6)
    ax.axhline(-0.5, color=INK_2, ls="--", lw=0.6)
    ax.set_ylim(-0.7, 0.7)
    ax.set_xlim(0, P.N_SAMPLES)
    ax.set_title("Rounding error per sample (in steps; always within +/-0.5)")
    ax.set_xlabel("sample")

    ax = fig.add_subplot(gs[2, 1])
    q = pkt.samples.astype(int)
    ax.hist(q, bins=np.arange(-128, 129, 8), color=ACCENT, edgecolor="white")
    ax.set_title("int8 values used (-128 = 0.0, 127 = 1.0)")
    ax.set_xlabel("int8 value")
    ax.set_ylabel("samples")
    return fig


# ---------------------------------------------------------------- logs

def _read_csv(path: str) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


EVENTS = ["sent", "dup", "reorder", "drop", "drop_burst"]


def plot_tx_log(tx_csv: str):
    """What ecg_gen.py did: heart rate sent, how accurately it kept time, and which packets it faulted."""
    d = _read_csv(tx_csv)
    seq = d["seq"].astype(int)
    ts = d["t_stream_s"].astype(float)
    rr = d["rr_ms"].astype(float)
    lab = d["label"]
    ev = d["event"]
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), height_ratios=[1.2, 0.8, 0.8, 0.25])
    fig.suptitle(f"ecg_gen.py run - {len(seq)} beats scheduled, {ts[-1]:.0f} s of ECG", x=0.01, ha="left")

    ax = axes[0]
    bpm = np.where(rr > 0, 60000.0 / np.maximum(rr, 1), np.nan)
    ax.plot(ts, bpm, color=GRID, lw=0.8, zorder=1)
    for name in P.LABEL_NAMES:
        m = lab == name
        if m.any():
            ax.scatter(ts[m], bpm[m], s=8 if name == "N" else 16, color=CLASS_COLORS[name], lw=0,
                       label=f"{name} ({m.sum()})", zorder=2 + (name != "N"))
    ax.set_title("Instant heart rate of every beat sent (60000 / rr_ms), coloured by label")
    ax.set_ylabel("bpm")
    ax.set_xlabel("ECG time (s)")
    ax.legend(loc="upper right", ncol=5, markerscale=1.5)

    ax = axes[1]
    if "late_ms" in d:
        late = d["late_ms"].astype(float)
        ax.plot(ts, late, color=ACCENT, lw=0.8)
        ax.set_title(f"Pacing: how late each packet left vs its scheduled time "
                     f"(p50 {np.median(late):.2f} ms, max {late.max():.1f} ms)")
        ax.set_ylabel("late (ms)")
        ax.set_xlabel("ECG time (s)")
    else:
        ax.text(0.5, 0.5, "log has no late_ms column", ha="center", transform=ax.transAxes, color=INK_2)

    ax = axes[2]
    for row, name in enumerate(EVENTS):
        m = ev == name
        if m.any():
            ax.scatter(seq[m], np.full(m.sum(), row), marker="|", s=80,
                       color=ACCENT if name == "sent" else (CRITICAL if name.startswith("drop") else SECOND))
    ax.set_yticks(range(len(EVENTS)), [f"{e} ({(ev == e).sum()})" for e in EVENTS])
    ax.set_ylim(-0.7, len(EVENTS) - 0.3)
    ax.set_title("Fault injection: what happened to each seq")
    ax.set_xlabel("seq")
    ax.grid(axis="y", visible=False)

    ax = axes[3]
    counts = [(n, (lab == n).sum()) for n in P.LABEL_NAMES]
    left = 0
    for n, c in counts:
        if c:
            ax.barh(0, c, left=left, color=CLASS_COLORS[n], edgecolor="white", lw=2, height=0.6)
            if c / len(lab) > 0.04:
                ax.text(left + c / 2, 0, f"{n} {c}", ha="center", va="center", fontsize=8, color="white")
            left += c
    ax.set_xlim(0, len(lab))
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Class mix of the stream")
    fig.tight_layout()
    return fig


def plot_rx_log(rx_csv: str, tx_csv: Optional[str] = None, speed: float = 1.0):
    """What rx_check.py saw: arrivals vs time, where the gaps are, jitter, and latency if tx_log is given."""
    r = _read_csv(rx_csv)
    seq = r["seq"].astype(int)
    trx = r["t_rx"].astype(float)
    rr = r["rr_ms"].astype(float)
    status = r["status"]
    t0 = trx[0]
    expected = np.arange(seq.min(), seq.max() + 1)
    missing = np.setdiff1d(expected, seq)

    n_rows = 3 if tx_csv else 2
    fig = plt.figure(figsize=(13, 3.6 * n_rows))
    gs = GridSpec(n_rows, 2, figure=fig, hspace=0.55, wspace=0.22)
    fig.suptitle(f"rx_check.py run - {len(seq)} packets, {len(missing)} missing, "
                 f"{(status == 'dup').sum()} duplicate, {(status == 'ooo').sum()} out of order", x=0.01, ha="left")

    ax = fig.add_subplot(gs[0, :])
    ok = status == "ok"
    ax.plot(trx[ok] - t0, seq[ok], ".", ms=3, color=ACCENT, label="in order")
    for name, mk in (("dup", "x"), ("ooo", "^")):
        m = status == name
        if m.any():
            ax.plot(trx[m] - t0, seq[m], mk, ms=6, color=SECOND, label=name)
    if len(missing):
        t_m = np.interp(missing, seq[ok], trx[ok] - t0)
        ax.plot(t_m, missing, "o", ms=6, mfc="none", mec=CRITICAL, label=f"missing ({len(missing)})")
    ax.set_title("Arrivals: seq number vs arrival time (a straight line = no problems)")
    ax.set_xlabel("time since first packet (s)")
    ax.set_ylabel("seq")
    ax.legend(loc="upper left")

    ax = fig.add_subplot(gs[1, 0])
    order = np.argsort(trx)
    s_o, t_o, rr_o, st_o = seq[order], trx[order], rr[order], status[order]
    consec = (np.diff(s_o) == 1) & (st_o[1:] == "ok") & (rr_o[1:] > 0)
    jit = (np.diff(t_o) * 1000 - rr_o[1:] / speed)[consec]
    if len(jit):
        lim = max(1.0, np.percentile(np.abs(jit), 99.5))
        ax.hist(np.clip(jit, -lim, lim), bins=60, color=ACCENT, edgecolor="white")
        ax.set_title(f"Jitter: gap between arrivals minus RR/speed (p99 |j| {np.percentile(np.abs(jit), 99):.2f} ms)")
    ax.set_xlabel("ms (negative = early, positive = late)")
    ax.set_ylabel("packets")

    ax = fig.add_subplot(gs[1, 1])
    labels = ["ok", "dup", "ooo", "missing"]
    vals = [ok.sum(), (status == "dup").sum(), (status == "ooo").sum(), len(missing)]
    cols = [ACCENT, SECOND, SECOND, CRITICAL]
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for yi, v in enumerate(vals[::-1]):
        ax.text(v, yi, f" {v}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(vals) * 1.2 + 1)
    ax.grid(axis="y", visible=False)
    ax.set_title("Packet status")

    if tx_csv:
        tx = _read_csv(tx_csv)
        sent = {int(s): float(t) for s, t, e in zip(tx["seq"], tx["t_wall"], tx["event"])
                if not e.startswith("drop")}
        first = {}
        for s, t in zip(seq, trx):
            first.setdefault(int(s), t)
        common = [s for s in first if s in sent]
        lat = np.array([(first[s] - sent[s]) * 1000 for s in common])
        ax = fig.add_subplot(gs[2, 0])
        ax.plot(common, lat, ".", ms=3, color=ACCENT)
        ax.set_title("Latency per packet: received minus sent (reordered packets wait one beat)")
        ax.set_xlabel("seq")
        ax.set_ylabel("ms")
        ax = fig.add_subplot(gs[2, 1])
        ax.hist(lat, bins=50, color=ACCENT, edgecolor="white", log=True)
        ax.set_ylabel("packets (log scale)")
        ax.set_title(f"Latency: p50 {np.median(lat):.2f} ms, p99 {np.percentile(lat, 99):.2f} ms")
        ax.set_xlabel("ms")
    return fig


# ---------------------------------------------------------------- live

class LiveDashboard:
    """Live window for rx_check.py: last beat, heart rate, arrivals and class counts."""

    def __init__(self, history: int = 120, speed: float = 1.0):
        self.history, self.speed = history, speed
        self.beats, self.bpm, self.seqs, self.t = [], [], [], []
        self.labels = np.zeros(5, int)
        self.last = None
        self.fig = plt.figure(figsize=(12, 7))
        gs = GridSpec(2, 3, figure=self.fig, hspace=0.45, wspace=0.3)
        self.ax_beat = self.fig.add_subplot(gs[0, :2])
        self.ax_cnt = self.fig.add_subplot(gs[0, 2])
        self.ax_bpm = self.fig.add_subplot(gs[1, :2])
        self.ax_txt = self.fig.add_subplot(gs[1, 2])
        self.fig.suptitle("rx_check.py - live", x=0.01, ha="left")
        if plt.get_backend().lower() != "agg":
            plt.ion()
            plt.show(block=False)

    def add(self, pkt: P.Packet, t_rx: float, samples: np.ndarray):
        self.last = (pkt, samples)
        self.beats.append((samples, _label(pkt.label)))
        self.beats = self.beats[-8:]
        self.bpm.append(60000.0 / pkt.rr_ms if pkt.rr_ms else np.nan)
        self.seqs.append(pkt.seq)
        self.t.append(t_rx)
        self.labels[pkt.label] += 1
        for lst in (self.bpm, self.seqs, self.t):
            del lst[:-self.history]

    def refresh(self, st=None):
        if self.last is None:
            return
        pkt, _ = self.last
        ax = self.ax_beat
        ax.cla()
        for k, (s, lab) in enumerate(self.beats):
            newest = k == len(self.beats) - 1
            ax.plot(s, color=CLASS_COLORS[lab], lw=1.8 if newest else 0.7, alpha=1.0 if newest else 0.3)
        ax.set_xlim(0, P.N_SAMPLES)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Latest beat: seq {pkt.seq}, record {pkt.record}, beat {pkt.beat}, "
                     f"label {_label(pkt.label)}, RR {pkt.rr_ms} ms (faint = previous 7)")

        ax = self.ax_bpm
        ax.cla()
        ax.plot(self.seqs, self.bpm, color=ACCENT, lw=1.0, marker=".", ms=3)
        ax.axhspan(60, 100, color=ACCENT, alpha=0.06)
        ax.set_title(f"Heart rate from rr_ms, last {len(self.seqs)} beats (band = 60-100 bpm)")
        ax.set_xlabel("seq")
        ax.set_ylabel("bpm")

        ax = self.ax_cnt
        ax.cla()
        names = list(P.LABEL_NAMES)[::-1]
        ax.barh(names, self.labels[::-1], color=[CLASS_COLORS[n] for n in names], height=0.6)
        for yi, v in enumerate(self.labels[::-1]):
            ax.text(v, yi, f" {v}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, max(1, self.labels.max()) * 1.3)
        ax.grid(axis="y", visible=False)
        ax.set_title("Beats received per class")

        ax = self.ax_txt
        ax.cla()
        ax.axis("off")
        if st is not None:
            rate = (len(self.t) - 1) / (self.t[-1] - self.t[0]) if len(self.t) > 1 and self.t[-1] > self.t[0] else 0
            lines = [("received", st.received), ("missing", st.missing), ("duplicates", st.dups),
                     ("out of order", st.out_of_order), ("bad packets", st.bad), ("rate", f"{rate:.1f} beats/s")]
            for k, (name, v) in enumerate(lines):
                bad = name in ("missing", "duplicates", "out of order", "bad packets") and v
                ax.text(0.0, 0.92 - k * 0.16, name, fontsize=10, color=INK_2, transform=ax.transAxes)
                ax.text(1.0, 0.92 - k * 0.16, str(v), fontsize=12, ha="right",
                        color=CRITICAL if bad else INK, transform=ax.transAxes)
            ax.set_title("Stream health")
        if plt.get_backend().lower() != "agg":
            self.fig.canvas.draw_idle()
            plt.pause(0.001)

    def save(self, path: str):
        self.fig.savefig(path, dpi=110, bbox_inches="tight")
