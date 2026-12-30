#!/usr/bin/env python3
"""Figure 11: Welch's t over the number of traces on Jetson Orin NX and Thor."""

import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "tvla/jetson/scripts/plot_jetson_tvla.py"), run_name="__main__"
)
