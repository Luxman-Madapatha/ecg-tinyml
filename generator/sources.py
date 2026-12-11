"""Beat sources for the generator: MIT-BIH through wfdb, a pre-extracted .npz, or a synthetic ECG.

Every source goes through the same pipeline so beats look the same whatever their origin:

    raw ECG (360 Hz) -> [optional noise, stage "pre"] -> band-pass 0.5-40 Hz -> [optional notch]
    -> resample to 125 Hz -> [optional noise, stage "post"] -> 187-sample window per R-peak
    -> min-max to 0..1 -> zero-pad
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import signal as sps

FS_RAW = 360
FS_OUT = 125
N_SAMPLES = 187
LABELS = "NSVFQ"

# MIT-BIH beat symbol -> AAMI class (0..4 = N, S, V, F, Q). Non-beat annotations are ignored.
AAMI = {**dict.fromkeys("NLRej", 0), **dict.fromkeys("AaJS", 1), **dict.fromkeys("VE", 2),
        "F": 3, **dict.fromkeys("/fQ", 4)}

NoiseFn = Callable[[np.ndarray, float], np.ndarray]


@dataclass
class BeatSet:
    record: np.ndarray      # (n,) uint16, 0 = synthetic
    beat_idx: np.ndarray    # (n,) uint32, index among the record's beat annotations
    label: np.ndarray       # (n,) uint8, AAMI 0..4
    rr_prev_ms: np.ndarray  # (n,) float32, 0 = unknown (first beat)
    rr_next_ms: np.ndarray  # (n,) float32, 0 = unknown (last beat)
    n_valid: np.ndarray     # (n,) uint8, samples before the zero padding
    samples: np.ndarray     # (n, 187) float32 in 0..1

    def __len__(self) -> int:
        return len(self.label)

    def take(self, idx) -> "BeatSet":
        return BeatSet(**{k: v[idx] for k, v in asdict(self).items()})

    def save(self, path: str) -> None:
        np.savez_compressed(path, **asdict(self))

    @staticmethod
    def load(path: str) -> "BeatSet":
        z = np.load(path)
        n_valid = z["n_valid"] if "n_valid" in z else np.full(len(z["label"]), N_SAMPLES, np.uint8)
        rr_next = z["rr_next_ms"] if "rr_next_ms" in z else np.zeros(len(z["label"]), np.float32)
        return BeatSet(z["record"], z["beat_idx"], z["label"], z["rr_prev_ms"], rr_next, n_valid,
                       z["samples"].astype(np.float32))

    @staticmethod
    def concat(sets: Sequence["BeatSet"]) -> "BeatSet":
        return BeatSet(**{k: np.concatenate([getattr(s, k) for s in sets]) for k in asdict(sets[0])})


# ---------------------------------------------------------------- noise

def make_noise(n: int, fs: float, kinds: Sequence[str], rng: np.random.Generator,
               mains_hz: float = 50.0) -> np.ndarray:
    """Equal-power mix of the requested noise kinds, scaled to unit total power."""
    t = np.arange(n) / fs
    parts = []
    for k in kinds:
        if k == "bw":  # baseline wander: breathing-rate drift
            p = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
                    for f in rng.uniform(0.1, 0.4, size=2))
        elif k == "emg":  # muscle: broadband
            p = rng.standard_normal(n)
        elif k == "mains":
            p = np.sin(2 * np.pi * mains_hz * t + rng.uniform(0, 2 * np.pi))
        else:
            raise ValueError(f"unknown noise kind {k!r} (use bw, emg, mains)")
        parts.append(p / (np.std(p) + 1e-12))
    if not parts:
        return np.zeros(n)
    mix = np.sum(parts, axis=0)
    return mix / (np.std(mix) + 1e-12)


def noise_adder(kinds: Sequence[str], snr_db: float, seed: Optional[int], mains_hz: float = 50.0) -> NoiseFn:
    """Return f(x, fs) that adds noise at the given SNR (signal power = variance of x)."""
    rng = np.random.default_rng(seed)

    def add(x: np.ndarray, fs: float) -> np.ndarray:
        p_sig = np.var(x)
        noise = make_noise(len(x), fs, kinds, rng, mains_hz)
        return x + noise * np.sqrt(p_sig / 10 ** (snr_db / 10))

    return add


# ---------------------------------------------------------------- pipeline

def preprocess(sig: np.ndarray, fs: float = FS_RAW, notch_hz: Optional[float] = None) -> np.ndarray:
    sos = sps.butter(3, [0.5, 40.0], btype="band", fs=fs, output="sos")
    y = sps.sosfiltfilt(sos, sig)
    if notch_hz:
        b, a = sps.iirnotch(notch_hz, 30.0, fs)
        y = sps.filtfilt(b, a, y)
    return sps.resample_poly(y, FS_OUT, int(fs))


def segment(y: np.ndarray, r_raw: np.ndarray, symbols: Sequence[str], record: int,
            fs_raw: float = FS_RAW, window: str = "kaggle", pre: int = 62) -> tuple[BeatSet, int]:
    """Cut one 187-sample beat per annotated R-peak from the 125 Hz signal y.

    window="kaggle":   start at the R-peak, length 1.2 x local median RR, zero-padded to 187
                       (Kachuee et al. 2018, the layout of the Kaggle MIT-BIH CSVs).
    window="centered": R-peak at index `pre`, always 187 real samples.
    Returns (beats, n_skipped). Beats too close to the record edges are skipped.
    """
    keep = np.array([s in AAMI for s in symbols], dtype=bool)
    r_raw = np.asarray(r_raw)[keep]
    labels = np.array([AAMI[s] for s, k in zip(symbols, keep) if k], dtype=np.uint8)
    beat_idx = np.arange(len(r_raw), dtype=np.uint32)
    rr = np.diff(r_raw) * 1000.0 / fs_raw
    rr_prev = np.r_[0.0, rr].astype(np.float32)
    rr_next = np.r_[rr, 0.0].astype(np.float32)
    r_out = np.round(r_raw * FS_OUT / fs_raw).astype(int)

    out, n_valid, ok = [], [], []
    for i, r in enumerate(r_out):
        if window == "kaggle":
            local = rr[max(0, i - 5):i + 5]
            med = float(np.median(local)) if len(local) else 800.0
            length = int(min(N_SAMPLES, round(1.2 * med * FS_OUT / 1000.0)))
            start = r
        elif window == "centered":
            length, start = N_SAMPLES, r - pre
        else:
            raise ValueError(f"unknown window {window!r}")
        if start < 0 or start + length > len(y):
            continue
        seg = y[start:start + length]
        lo, hi = seg.min(), seg.max()
        if hi - lo < 1e-9:
            continue
        beat = np.zeros(N_SAMPLES, np.float32)
        beat[:length] = (seg - lo) / (hi - lo)
        out.append(beat)
        n_valid.append(length)
        ok.append(i)

    ok = np.array(ok, dtype=int)
    beats = BeatSet(record=np.full(len(ok), record, np.uint16), beat_idx=beat_idx[ok], label=labels[ok],
                    rr_prev_ms=rr_prev[ok], rr_next_ms=rr_next[ok], n_valid=np.array(n_valid, np.uint8),
                    samples=np.array(out, np.float32).reshape(-1, N_SAMPLES))
    return beats, int(keep.sum()) - len(ok)


def _pipeline(sig: np.ndarray, r_raw, symbols, record: int, fs: float, window: str,
              notch_hz: Optional[float], noise: Optional[NoiseFn], noise_stage: str,
              trace: Optional[dict] = None) -> BeatSet:
    """If `trace` is a dict, every intermediate signal is stored in it for viz.plot_pipeline."""
    clean = sig
    if noise and noise_stage == "pre":
        sig = noise(sig, fs)
    y = preprocess(sig, fs, notch_hz)
    if noise and noise_stage == "post":
        y = noise(y, FS_OUT)
    beats, skipped = segment(y, np.asarray(r_raw), symbols, record, fs, window)
    if trace is not None:
        trace.update(record=record, fs_raw=fs, raw_clean=np.asarray(clean), raw_in=np.asarray(sig),
                     y125=y, r_raw=np.asarray(r_raw), symbols=list(symbols), notch_hz=notch_hz,
                     window=window, noise_stage=noise_stage if noise else None, beats=beats)
    print(f"[source] record {record}: {len(beats)} beats ({skipped} skipped at edges) "
          f"counts {dict(zip(LABELS, np.bincount(beats.label, minlength=5).tolist()))}", file=sys.stderr)
    return beats



# ---------------------------------------------------------------- sources

def load_mitbih(record: int, data_dir: Optional[str] = None, lead: str = "MLII", window: str = "kaggle",
                notch_hz: Optional[float] = None, noise: Optional[NoiseFn] = None,
                noise_stage: str = "pre", trace: Optional[dict] = None) -> BeatSet:
    """Read one MIT-BIH record. Uses data_dir if it holds the files, else streams from PhysioNet."""
    import wfdb  # pip install wfdb

    if data_dir and os.path.exists(os.path.join(data_dir, f"{record}.hea")):
        path, kw = os.path.join(data_dir, str(record)), {}
    else:
        path, kw = str(record), {"pn_dir": "mitdb"}
    rec = wfdb.rdrecord(path, **kw)
    ann = wfdb.rdann(path, "atr", **kw)
    if lead in rec.sig_name:
        ch = rec.sig_name.index(lead)
    else:
        ch = 0
        print(f"[source] record {record}: no {lead} lead, using {rec.sig_name[0]}", file=sys.stderr)
    sig = np.nan_to_num(rec.p_signal[:, ch])
    return _pipeline(sig, ann.sample, ann.symbol, record, rec.fs, window, notch_hz, noise, noise_stage, trace)


def load_npz(path: str, records: Optional[Sequence[int]] = None, noise: Optional[NoiseFn] = None) -> BeatSet:
    """Load beats saved by extract.py / BeatSet.save. Noise, if any, is added per beat (an approximation)."""
    beats = BeatSet.load(path)
    if records:
        beats = beats.take(np.isin(beats.record, list(records)))
    if noise:
        s = beats.samples.copy()
        for i, n in enumerate(beats.n_valid):
            x = noise(s[i, :n].astype(np.float64), FS_OUT)
            s[i, :n] = (x - x.min()) / (x.max() - x.min() + 1e-12)
        beats.samples = s
    return beats


def synthetic(n_beats: int = 600, hr: float = 72.0, hrv: float = 0.03, rhythm: str = "normal",
              seed: Optional[int] = None, window: str = "kaggle", notch_hz: Optional[float] = None,
              noise: Optional[NoiseFn] = None, noise_stage: str = "pre",
              trace: Optional[dict] = None) -> BeatSet:
    """Gaussian-wave ECG (P, Q, R, S, T) at 360 Hz, labelled N, run through the same pipeline.

    rhythm="normal": RR = 60/hr x (1 + hrv x N(0,1)).
    rhythm="afib":   irregularly irregular RR (uniform +/-40 %), no P waves, 4-8 Hz f-waves.
    A stand-in until neurokit2.ecg_simulate is wired in for section 2.3.
    """
    rng = np.random.default_rng(seed)
    n = n_beats + 2  # one extra beat each side so the edges are not lost to windowing
    mean_rr = 60.0 / hr
    if rhythm == "afib":
        rr = mean_rr * rng.uniform(0.6, 1.4, n)
    elif rhythm == "normal":
        rr = mean_rr * (1 + hrv * rng.standard_normal(n))
    else:
        raise ValueError(f"unknown rhythm {rhythm!r}")
    rr = np.clip(rr, 0.25, 2.5)
    t_r = 1.0 + np.concatenate([[0.0], np.cumsum(rr[1:])])
    fs = FS_RAW
    total = int((t_r[-1] + 2.0) * fs)
    t = np.arange(total) / fs
    x = np.zeros(total)
    # (offset s, amplitude mV, width s); T offset scales with sqrt(RR) like the QT interval
    waves = {"P": (-0.16, 0.15, 0.025), "Q": (-0.035, -0.12, 0.010), "R": (0.0, 1.0, 0.012),
             "S": (0.035, -0.25, 0.012), "T": (0.30, 0.30, 0.06)}
    for tr, r in zip(t_r, rr):
        for name, (off, amp, w) in waves.items():
            if name == "P" and rhythm == "afib":
                continue
            c = tr + (off * np.sqrt(r) if name == "T" else off)
            lo, hi = max(0, int((c - 5 * w) * fs)), min(total, int((c + 5 * w) * fs) + 1)
            x[lo:hi] += amp * np.exp(-0.5 * ((t[lo:hi] - c) / w) ** 2)
    if rhythm == "afib":
        for f in rng.uniform(4, 8, 3):
            x += 0.02 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    r_raw = np.round(t_r * fs).astype(int)
    beats = _pipeline(x, r_raw, ["N"] * n, 0, fs, window, notch_hz, noise, noise_stage, trace)
    return beats.take(slice(0, n_beats))
