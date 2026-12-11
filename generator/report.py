#!/usr/bin/env python3
"""Charts of a finished run from the CSV logs.

  python report.py --tx tx_log.csv                          # generator side only
  python report.py --tx tx_log.csv --rx rx_log.csv --speed 10 --out figs
  python report.py --tx tx_log.csv --rx rx_log.csv --show   # open windows instead of saving
"""
import argparse
import sys

import matplotlib


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tx", help="tx_log.csv from ecg_gen.py")
    p.add_argument("--rx", help="rx_log.csv from rx_check.py")
    p.add_argument("--speed", type=float, default=1.0, help="speed the generator ran at")
    p.add_argument("--out", default="figs", help="folder for the PNGs")
    p.add_argument("--show", action="store_true")
    a = p.parse_args(argv)
    if not (a.tx or a.rx):
        p.error("give --tx and/or --rx")
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import viz

    figs = []
    if a.tx:
        figs.append((viz.plot_tx_log(a.tx), "6_tx_log"))
    if a.rx:
        figs.append((viz.plot_rx_log(a.rx, a.tx, a.speed), "5_rx_check"))
    for fig, name in figs:
        path = viz.save_or_show(fig, name, None if a.show else a.out, show=False)
        if path:
            print(f"saved {path}")
    if a.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
