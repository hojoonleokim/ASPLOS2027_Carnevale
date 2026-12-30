#!/usr/bin/env python3
"""Figure 7: simulated and measured cycles of 304 kernels on H100."""

import csv
import subprocess

from common import *

args = arguments(__doc__, "fig7")
subprocess.run([sys.executable, str(ROOT / "hw/sim/tables/accuracy.py")], check=True)
with open(ROOT / "hw/sim/tables/data/sim_vs_hw_kernels.csv") as f:
    kernels = [r for r in csv.DictReader(f) if r["group"] == "figure 7"]
SERIES = (
    ("LLM, $S{=}1024$", "#2a78d6", ("_S1024",)),
    ("LLM, $S{=}2048/4096$", "#4a3aa7", ("_S2048", "_S4096")),
    ("ResNet-20 / BERT-Base", "#eb6834", ("ResNet-20", "BERT-Base")),
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.linewidth": 0.5,
        "xtick.major.size": 1.6,
        "xtick.major.width": 0.5,
        "ytick.major.size": 1.6,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(figsize=(3.33, 1.72))
fig.subplots_adjust(left=0.115, right=0.525, bottom=0.165, top=0.975)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color(SPINE)
ax.tick_params(pad=1.5, colors=INK)
ax.set_axisbelow(True)
top = max(max(float(r["hw_cycles"]), float(r["sim_cycles"])) for r in kernels)
limits = (3e3, 10.0 ** np.ceil(np.log10(top)))
ax.plot(limits, limits, color=MUTED, lw=0.5, zorder=1)
for z, (label, color, ends) in enumerate(SERIES):
    chosen = [r for r in kernels if r["workload"].endswith(ends)]
    ax.scatter(
        [float(r["hw_cycles"]) for r in chosen],
        [float(r["sim_cycles"]) for r in chosen],
        s=9,
        c=color,
        edgecolors="white",
        linewidths=0.25,
        zorder=3 + z,
        label=label,
    )
ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
ax.set_aspect("equal", adjustable="box")
powers = range(4, int(np.log10(limits[1])) + 1)
ax.set_xticks([10.0**k for k in powers], [f"$10^{k}$" for k in powers])
ax.set_yticks([10.0**k for k in powers], [f"$10^{k}$" for k in powers])
ax.minorticks_off()
ax.grid(color=GRID, lw=0.4, zorder=0)
ax.tick_params(labelsize=7)
ax.set_xlabel("Measured cycles (NCU)", fontsize=7, labelpad=1.5)
ax.set_ylabel("Simulated cycles", fontsize=7, labelpad=1.5)
ax.legend(
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False,
    fontsize=7,
    handlelength=0.9,
    handletextpad=0.3,
    borderaxespad=0,
    labelspacing=0.6,
    scatterpoints=1,
    markerscale=1.5,
)
save(fig, args.out, bbox_inches="tight", pad_inches=0.01)
