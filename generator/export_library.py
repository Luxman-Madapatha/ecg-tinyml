#!/usr/bin/env python3
"""Mode D: export a LIBRARY of ECG records for the ESP32-C5 node, to switch between in testing.

  python export_library.py                                   # the default test set of 8 records, full 30 min
  python export_library.py --records 100 119 201 233         # your choice
  python export_library.py --records all --minutes 5         # every MIT-BIH record, 5 min each
  python export_library.py --synthetic 3 --minutes 5         # no wfdb / internet: 3 synthetic records

Records are packed losslessly (about 1 byte per sample: a 30-minute record is about 0.7 MB instead of
1.3 MB), so the C5's 6.4 MB 'ecgdata' partition (8 MB flash) holds about 9 full records.

Outputs (in --out, default library_image/):
  ecg_library.bin            flash image for the node's 'ecgdata' partition (analog_image.h: ai_lib_header_t ...)
  annotations_<record>.csv   every played beat of each record (the ground truth for scoring)
  library.txt                index, record, minutes, beats per class, size; the flash command

On the node: key i lists the records, n / m next / previous, 0-9 by index; the button = next record.
The hub starts afresh at each switch (new patient). Split a log with several records into one log per
record with stream_fw/tools/split_log.py before scoring it.
"""
from __future__ import annotations

import argparse
import csv
import os
import struct
import sys
import time
import zlib

import numpy as np

import export_analog as EA
import sources as S

LIB_MAGIC = 0x4C474345  # "ECGL"
LIB_HEADER = struct.Struct("<IHHHHII44x")
LIB_ENTRY = struct.Struct("<IIHHI")
PARTITION_SIZE = 0x670000      # stream_fw/node/partitions.csv
PARTITION_OFFSET = 0x190000
ALIGN = 16

# One record per behaviour the hub's features react to (see the section 3 doc).
DEFAULT_SET = [100, 119, 201, 208, 219, 221, 232, 233]
ALL = [100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124,
       200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 230,
       231, 232, 233, 234]  # the 44 non-paced records
NOTES = {100: "normal rhythm", 119: "V bigeminy, frequent V", 201: "AF episodes", 208: "many V and F beats",
         219: "AF with V beats", 221: "AF throughout", 232: "S beats, long pauses", 233: "frequent V, V runs",
         116: "clips in the recording", 203: "AF, noisy", 207: "noisy, bundle-branch blocks"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", nargs="*", default=[str(r) for r in DEFAULT_SET], help="record numbers, or 'all'")
    p.add_argument("--synthetic", type=int, default=0, help="N synthetic records instead of MIT-BIH")
    p.add_argument("--minutes", type=float, default=0, help="0 = whole record")
    p.add_argument("--data-dir")
    p.add_argument("--lead", default="MLII")
    p.add_argument("--codes-per-mv", type=float, default=600.0)
    p.add_argument("--raw", action="store_true", help="do not pack the samples (2 bytes each)")
    p.add_argument("--partition-size", type=lambda v: int(v, 0), default=PARTITION_SIZE)
    p.add_argument("--out", default="library_image")
    a = p.parse_args(argv)

    if a.synthetic:
        recs = list(range(a.synthetic))
    elif len(a.records) == 1 and a.records[0].lower() == "all":
        recs = ALL
    else:
        recs = [int(r) for r in a.records]
    if not recs or len(recs) > 64:
        sys.exit("give 1 to 64 records")

    os.makedirs(a.out, exist_ok=True)
    images, rows = [], []
    for i, rec in enumerate(recs):
        ns = argparse.Namespace(record=rec, synthetic=bool(a.synthetic), pvc=0.05 + 0.05 * (i % 4), seed=i,
                                data_dir=a.data_dir, lead=a.lead, minutes=a.minutes or (5 if a.synthetic else 0))
        sig, ann_s, ann_sym, number = EA.load(ns)
        if a.synthetic:
            number = 9000 + i  # distinct numbers so the hub sees a change of patient
        img, keep, codes, clipped = EA.build_record(sig, ann_s, ann_sym, number, a.codes_per_mv, ns.minutes,
                                                     pack=not a.raw)
        if not a.raw:  # check the packing round-trips (lossless) before trusting it on the board
            h = EA.HEADER.unpack(img[:EA.HEADER.size])
            back = EA.unpack_codes(img[EA.HEADER.size:EA.HEADER.size + h[12]], len(codes))
            assert np.array_equal(back, codes), f"record {rec}: packing is not lossless"
        images.append(img)
        counts = np.bincount([S.AAMI[y] for _, y in keep], minlength=5)
        rows.append((i, number, len(codes) / EA.FS / 60, counts, len(img), clipped))
        with open(os.path.join(a.out, f"annotations_{number}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mark", "sample", "symbol", "label"])
            for k, (s_, y) in enumerate(keep):
                w.writerow([k, s_, y, S.LABELS[S.AAMI[y]]])
        print(f"  {i}: record {number}  {rows[-1][2]:.1f} min  {len(img) / 1e6:.2f} MB  "
              f"N/S/V/F/Q {'/'.join(map(str, counts))}" + (f"  clipped {clipped:.2f} %" if clipped > 0.05 else ""))

    table_len = LIB_HEADER.size + len(images) * LIB_ENTRY.size
    off = (table_len + ALIGN - 1) // ALIGN * ALIGN
    entries, body = [], bytearray()
    for img, row in zip(images, rows):
        entries.append(LIB_ENTRY.pack(off, len(img), row[1], 0, 0))
        pad = (-len(img)) % ALIGN
        body += img + bytes(pad)
        off += len(img) + pad
    table = b"".join(entries)
    head = LIB_HEADER.pack(LIB_MAGIC, 1, LIB_HEADER.size, len(images), LIB_ENTRY.size, zlib.crc32(table),
                           int(time.time()))
    lib = head + table
    lib += bytes((-len(lib)) % ALIGN) + body
    if len(lib) > a.partition_size:
        sys.exit(f"library {len(lib) / 1e6:.2f} MB > partition {a.partition_size / 1e6:.2f} MB: "
                 "fewer records or --minutes")
    with open(os.path.join(a.out, "ecg_library.bin"), "wb") as f:
        f.write(lib)

    lines = [f"ecg_library.bin: {len(images)} records, {len(lib) / 1e6:.2f} MB of {a.partition_size / 1e6:.2f} MB "
             f"({'raw' if a.raw else 'packed'})", "",
             "index  record  minutes  N/S/V/F/Q             MB    shows"]
    for i, number, mins, counts, size, _ in rows:
        lines.append(f"{i:5d}  {number:6d}  {mins:7.1f}  {'/'.join(map(str, counts)):20s}  {size / 1e6:4.2f}  "
                     f"{NOTES.get(number, '')}")
    lines += ["", "Flash it (node C5 on COM9, ESP-IDF terminal, from stream_fw\\node, after flashing the new firmware):",
              f"  parttool.py --port COM9 write_partition --partition-name ecgdata --input "
              f"..\\..\\generator\\{a.out}\\ecg_library.bin",
              "or:", f"  esptool.py --chip esp32c5 --port COM9 write_flash 0x{PARTITION_OFFSET:X} "
              f"..\\..\\generator\\{a.out}\\ecg_library.bin",
              "", "Node keys: i list, n next, m previous, 0-9 by index; button = next record."]
    with open(os.path.join(a.out, "library.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
