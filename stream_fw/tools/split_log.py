#!/usr/bin/env python3
"""Split a hub (or host_stream) log that covers several records into one log per record.

With a record library on the node (generator/export_library.py) one logging session can play several
records (node keys n / m / 0-9, or its button). The scorers (mode_d_check.py, 10_s3_check.py --logs)
score one record per log, so split first:

  python split_log.py hub_log.txt              -> hub_log_rec100.txt, hub_log_rec233.txt, ...
  python split_log.py hub_log.txt --out logs/

A new part starts at every S line whose record differs from the one before. Lines before the first S
line (boot, link setup) go into every part, so each part reads like a log of its own. A record played
twice gets _2, _3 ... on its name. Works on raw logs and on serial_log.py logs ("<pc time>|<line>").
"""
from __future__ import annotations

import argparse
import os
import re
import sys

S_LINE = re.compile(r"(?:^|\|)S,(\d+),(\d+)\s*$")


def split(path, out_dir=None):
    stem, ext = os.path.splitext(os.path.basename(path))
    out_dir = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    preamble, parts, cur, rec = [], [], None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = S_LINE.search(line.strip())
        if m and int(m.group(2)) != rec:
            rec = int(m.group(2))
            cur = [rec, list(preamble)]
            parts.append(cur)
        if cur is None:
            preamble.append(line)
        else:
            cur[1].append(line)
    if not parts:
        print(f"{path}: no S line (record start) found: nothing to split")
        return []
    seen, written = {}, []
    for rec, lines in parts:
        seen[rec] = seen.get(rec, 0) + 1
        name = f"{stem}_rec{rec}" + (f"_{seen[rec]}" if seen[rec] > 1 else "") + (ext or ".txt")
        dst = os.path.join(out_dir, name)
        with open(dst, "w", encoding="utf-8") as f:
            f.writelines(lines)
        beats = sum(1 for l in lines if re.search(r"(?:^|\|)M,\d+,", l))
        print(f"  record {rec}: {beats} true beats -> {dst}")
        written.append(dst)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", help="folder for the parts (default: next to each log)")
    a = p.parse_args(argv)
    for path in a.logs:
        print(path)
        split(path, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
