#!/usr/bin/env python3
"""Table 1: area and power of the hardware extension."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "hw/rtl/results/recompute_tables.py"), run_name="__main__")
