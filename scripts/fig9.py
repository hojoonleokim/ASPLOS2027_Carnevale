#!/usr/bin/env python3
"""Figure 9: slowdown on RTX 5090."""

from common import *

args = arguments(__doc__, "fig9", "sw/logs/rtx5090")
sw = software(args.logs, "sm_120")
GROUPS = {
    "Llama-3-8B": {phase: slowdowns(sw, "llama3-8b_S128_b1", phase) for phase in PHASES},
    "ResNet-20": {"inference": slowdowns(sw, "resnet20_b1")},
    "BERT-Base": {"inference": slowdowns(sw, "bert-base_b1")},
    "ResNet-20 ": {"training": slowdowns(sw, "resnet20-train_b128")},
}
rows = {(model.strip(), phase): v for model, phases in GROUPS.items() for phase, v in phases.items()}
show(NAMES[:4], rows)

plt.rcParams.update(
    {
        "font.size": FS,
        "axes.linewidth": 0.5,
        "xtick.major.size": 0,
        "ytick.major.size": 1.6,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(figsize=(218.432266 / 72, 93.59016 / 72))
cap, unit = 24, 0.75
bars(ax, rows, cap, unit, cap + 3.1 * unit)
style(ax)
ax.set_yticks(range(0, cap + 1, 4))
group_labels(ax, GROUPS, 93.59016 * (0.806 - 0.178))
legend(
    ax,
    4,
    (0, 2, 1, 3),
    ncol=2,
    fontsize=FS,
    bbox_to_anchor=(0.5, 1.03),
    handlelength=1.3,
    handleheight=0.85,
    columnspacing=1.1,
    handletextpad=0.4,
    labelspacing=0.25,
)
fig.subplots_adjust(left=0.087, right=0.996, top=0.806, bottom=0.178)
save(fig, args.out)
