#!/usr/bin/env python3
"""Table 3: leakage tests on Jetson Orin NX and Thor."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "tvla/jetson/scripts/recompute_table.py"), run_name="__main__")
