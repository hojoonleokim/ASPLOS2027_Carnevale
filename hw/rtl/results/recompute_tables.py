#!/usr/bin/env python3
"""Table 1 and the minimum clock periods (Section 7.3.2) from the synthesis results in this folder."""

import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
AREA, DYNAMIC, LEAKAGE = 0.038, 0.056 * 1.83 / 0.50, 0.056  # 40 nm to 4N; the dynamic power also from 0.50 to 1.83 GHz
SM_MM2, SM_WATT = 814 / 144, 700 / 132  # H100 die area per SM of the full die, board power per enabled SM
PAPER = {  # mm2, 4N mm2, % of an SM, mW, 4N mW, % of an SM
    "LATC": "0.075 0.003 0.05 56.2 11.5 0.22",
    "CSPRNG Cores + ctrl.": "0.709 0.027 0.48 76.3 15.6 0.29",
    "PINI Cores": "0.693 0.026 0.47 236.0 48.4 0.91",
    "Total": "1.478 0.056 0.99 368.6 75.5 1.42",
}
PAPER_PS = {
    "LATC": "443",
    "CSPRNG Core: AES engine": "489",
    "PINI Core: arithmetic lane": "466",
    "PINI Core: logic lane": "276",
}


def rounded(x, digits):
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def main():
    total, bad = {}, 0
    for r in csv.DictReader(open(HERE / "area_power_40nm_2ns.csv")):
        for unit in (r["table_row"], "Total"):
            t = total.setdefault(unit, [0.0, 0.0, 0.0])
            for i, k in enumerate(("area_um2", "power_dynamic_w", "power_leakage_w")):
                t[i] += float(Fraction(r["count_per_sm"])) * float(r[k])
    print(f"{'per SM':32s}{'mm2 (40 nm)':>12s}{'mm2 (4N)':>10s}{'%':>7s}{'mW (40 nm)':>12s}{'mW (4N)':>9s}{'%':>7s}")
    for unit, paper in PAPER.items():
        area, dynamic, leakage = total[unit]
        area /= 1e6
        area_4n, watt_4n = area * AREA, dynamic * DYNAMIC + leakage * LEAKAGE
        v = (
            rounded(area, 3),
            rounded(area_4n, 3),
            rounded(100 * area_4n / SM_MM2, 2),
            rounded(1e3 * (dynamic + leakage), 1),
            rounded(1e3 * watt_4n, 1),
            rounded(100 * watt_4n / SM_WATT, 2),
        )
        verdict = "OK" if " ".join(v) == paper else "paper: " + paper
        bad += verdict != "OK"
        print(f"{unit:32s}{v[0]:>12s}{v[1]:>10s}{v[2]:>7s}{v[3]:>12s}{v[4]:>9s}{v[5]:>7s}   {verdict}")
    print(f"\n{'minimum clock period':32s}{'ps (40 nm)':>12s}{'ps (ASAP7)':>12s}")
    for r in csv.DictReader(open(HERE / "min_clock_period.csv")):
        nm40, asap7 = (rounded(1e3 * float(r[k]), 0) for k in ("period_40nm_ns", "period_asap7_ns"))
        paper = PAPER_PS.get(r["unit"])
        bad += paper not in (None, asap7)
        verdict = "" if paper is None else "OK" if paper == asap7 else "paper: " + paper
        print(f"{r['unit']:32s}{nm40:>12s}{asap7:>12s}   {verdict}".rstrip())
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
