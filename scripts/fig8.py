#!/usr/bin/env python3
"""Figure 8: slowdown of Llama-3-8B on H100 over the prompt length."""

from common import *

sys.path.insert(0, str(ROOT / "hw/sim/tables"))
import recompute_hw as hw

SEQ_LENS = (1024, 2048, 4096)
args = arguments(__doc__, "fig8", "sw/logs/h100")
sw = software(args.logs, "sm_90")
rows = {}
for phase, i in (("end-to-end", 2), ("prefill", 0), ("decode", 1)):
    for s in SEQ_LENS:
        rows[phase, s] = slowdowns(sw, f"llama3-8b_S{s}_b1", phase) + [hw.slowdown(f"Llama-3-8B_S{s}_b1")[i]]
show(NAMES[:5], rows)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.linewidth": 0.5,
        "xtick.major.size": 0,
        "ytick.major.size": 1.6,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
    }
)
size, top, bottom, cap = (2.7, 1.52), 0.86, 0.30, 64
points = size[1] * 72 * (top - bottom)
cut = max(sum(v > cap for v in values if v) for values in rows.values())
scale = 1.0 if cut <= 1 else 0.69 if cut == 2 else 0.48
unit, row = cap / 16 * scale, 6.7 if cut <= 2 else 5.3
label_y = cap + 2.6 * unit + 0.03 * cap * scale
fig, ax = plt.subplots(figsize=size)
bars(ax, rows, cap, unit, label_y, row * cap / points)
for g, values in enumerate(rows.values()):
    for s, v in enumerate(values):
        if v and 0.83 * cap < v <= cap:
            ax.text(
                g - 0.41 + 0.164 * (s + 0.5) + 0.0705,
                v + 0.03 * cap,
                rf"{v:.0f}$\times$",
                ha="right",
                va="bottom",
                fontsize=FS,
                color=INK,
                zorder=7,
            )
style(ax)
ax.set_yticks(range(0, cap + 1, 16))
ax.set_xticks(range(len(rows)), [s for _, s in rows])
below = ax.get_xaxis_transform()
for i, phase in enumerate(("End-to-End", "Prefill", "Decode")):
    left, right, y = 3 * i - 0.42, 3 * i + 2.42, -0.135
    ax.plot(
        [left, left, right, right], [y + 0.028, y, y, y + 0.028], color=MUTED, lw=0.5, transform=below, clip_on=False
    )
    ax.text((left + right) / 2, y - 0.035, phase, transform=below, ha="center", va="top", fontsize=FS, color=INK)
ax.text(
    (len(rows) - 1) / 2, -0.30, "Input tokens ($S$)", transform=below, ha="center", va="top", fontsize=FS, color=INK
)
labels = (label_y - cap) / cap * points + row * max(cut - 1, 0) + 1.165 * FS
legend(
    ax,
    5,
    (0, 3, 1, 4, 2),
    ncol=3,
    fontsize=4.65,
    bbox_to_anchor=(0.45, max(1.368, 1 + (labels + 2.35 - 0.5 * 4.65) / points)),
    handlelength=0.95,
    handleheight=0.82,
    columnspacing=0.45,
    handletextpad=0.28,
    labelspacing=0.24,
)
fig.subplots_adjust(left=0.075, right=0.995, top=top, bottom=bottom)
save(fig, args.out, bbox_inches="tight", pad_inches=0.02)
