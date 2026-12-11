"""Beat packet wire format v1, shared by ecg_gen.py, rx_check.py and the firmware (ecg_packet.h).

Little-endian, packed, no padding:

    magic  u16   0xEC67
    ver    u8    1
    seq    u32   increments by 1 per scheduled beat (also for beats dropped by fault injection)
    record u16   MIT-BIH record number, 0 = synthetic
    beat   u32   beat index inside the record
    label  u8    AAMI class 0..4 = N,S,V,F,Q
    rr_ms  u16   RR interval to the previous beat in ms, 0 = unknown
    fmt    u8    0 = 187 x int8, 1 = 187 x float32
    ---- 17-byte header ----
    samples      187 x int8 (204 B total) or 187 x float32 (765 B total)
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0xEC67
VERSION = 1
N_SAMPLES = 187
FMT_INT8 = 0
FMT_F32 = 1
LABEL_NAMES = "NSVFQ"

HEADER = struct.Struct("<HBIHIBHB")
HEADER_SIZE = HEADER.size  # 17
PACKET_SIZE = {FMT_INT8: HEADER_SIZE + N_SAMPLES, FMT_F32: HEADER_SIZE + 4 * N_SAMPLES}

# Default int8 quantization for a 0..1 input: q = round(x / scale) + zero_point.
# Keep these equal to the input tensor's (scale, zero_point) of the quantized .tflite model,
# so the hub can memcpy the 187 bytes straight into the input tensor with no rescaling.
DEFAULT_Q_SCALE = 1.0 / 255.0
DEFAULT_Q_ZP = -128


@dataclass
class Packet:
    seq: int
    record: int
    beat: int
    label: int
    rr_ms: int
    fmt: int
    samples: np.ndarray  # int8 or float32, length 187

    def as_float(self, scale: float = DEFAULT_Q_SCALE, zp: int = DEFAULT_Q_ZP) -> np.ndarray:
        if self.fmt == FMT_F32:
            return self.samples.astype(np.float32)
        return ((self.samples.astype(np.float32) - zp) * scale).astype(np.float32)


def quantize(x: np.ndarray, scale: float = DEFAULT_Q_SCALE, zp: int = DEFAULT_Q_ZP) -> np.ndarray:
    return np.clip(np.round(np.asarray(x) / scale) + zp, -128, 127).astype(np.int8)


def pack(seq: int, record: int, beat: int, label: int, rr_ms: float, samples: np.ndarray,
         fmt: int = FMT_INT8, scale: float = DEFAULT_Q_SCALE, zp: int = DEFAULT_Q_ZP) -> bytes:
    samples = np.asarray(samples)
    if samples.shape != (N_SAMPLES,):
        raise ValueError(f"expected {N_SAMPLES} samples, got {samples.shape}")
    hdr = HEADER.pack(MAGIC, VERSION, seq & 0xFFFFFFFF, int(record) & 0xFFFF, int(beat) & 0xFFFFFFFF,
                      int(label), int(min(max(round(rr_ms), 0), 0xFFFF)), fmt)
    if fmt == FMT_INT8:
        body = quantize(samples, scale, zp).tobytes()
    elif fmt == FMT_F32:
        body = samples.astype("<f4").tobytes()
    else:
        raise ValueError(f"unknown fmt {fmt}")
    return hdr + body


class PacketError(ValueError):
    pass


def unpack(data: bytes) -> Packet:
    if len(data) < HEADER_SIZE:
        raise PacketError(f"short packet ({len(data)} B)")
    magic, ver, seq, record, beat, label, rr_ms, fmt = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise PacketError(f"bad magic 0x{magic:04X}")
    if ver != VERSION:
        raise PacketError(f"unsupported version {ver}")
    if fmt not in PACKET_SIZE:
        raise PacketError(f"unknown fmt {fmt}")
    if len(data) != PACKET_SIZE[fmt]:
        raise PacketError(f"length {len(data)} != {PACKET_SIZE[fmt]} for fmt {fmt}")
    if label >= len(LABEL_NAMES):
        raise PacketError(f"bad label {label}")
    dtype = np.int8 if fmt == FMT_INT8 else np.dtype("<f4")
    samples = np.frombuffer(data, dtype=dtype, offset=HEADER_SIZE, count=N_SAMPLES).copy()
    return Packet(seq, record, beat, label, rr_ms, fmt, samples)
