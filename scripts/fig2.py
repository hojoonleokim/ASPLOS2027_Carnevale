#!/usr/bin/env python3
"""Figure 2: slowdown on H100."""

from common import *

sys.path.insert(0, str(ROOT / "hw/sim/tables"))
import recompute_hw as hw

args = arguments(__doc__, "fig2", "sw/logs/h100")
sw = software(args.logs, "sm_90")


def bars_of(cell, record, phase=None, fhe=None):
    projected = hw.slowdown(record)
    projected = projected[("prefill", "decode", "end-to-end").index(phase)] if phase else projected[0]
    return slowdowns(sw, cell, phase) + [projected, hw.FHE_MS[fhe] / hw.latency[record]["plain"][0] if fhe else None]


GROUPS = {
    "Llama-3-8B": {
        phase: bars_of("llama3-8b_S128_b1", "Llama-3-8B_S128_b1", phase, "llama" if phase == "prefill" else None)
        for phase in PHASES
    },
    "Qwen3-14B": {phase: bars_of("qwen3-14b_S128_b1", "Qwen3-14B_S128_b1", phase) for phase in PHASES},
    "ResNet-20": {"inference": bars_of("resnet20_b1", "ResNet-20_b1", fhe="resnet")},
    "BERT-Base": {"inference": bars_of("bert-base_b1", "BERT_b1", fhe="bert")},
    "ResNet-20 ": {"training": bars_of("resnet20-train_b128", "train:resnet20_b128")},
}
rows = {(model.strip(), phase): v for model, phases in GROUPS.items() for phase, v in phases.items()}
show(NAMES, rows)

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
fig, ax = plt.subplots(figsize=(350.552344 / 72, 98.52 / 72))
cap, unit = 24, 0.75
bars(ax, rows, cap, unit, cap + 3.1 * unit)
style(ax)
ax.set_yticks(range(0, cap + 1, 6))
group_labels(ax, GROUPS, 98.52 * (0.711 - 0.170))
legend(
    ax,
    6,
    (0, 3, 1, 4, 2, 5),
    ncol=3,
    fontsize=FS,
    bbox_to_anchor=(0.5, 1.225),
    handlelength=1.3,
    handleheight=0.85,
    columnspacing=1.2,
    handletextpad=0.4,
    labelspacing=0.30,
)
fig.subplots_adjust(left=0.0545, right=0.998, top=0.711, bottom=0.170)
save(fig, args.out)
