#!/usr/bin/env python3
"""Figure 10: throughput over the batch size on RTX 5090."""

from common import *

PANELS = (
    ("ResNet-20\ntraining", "resnet20-train", (8, 16, 32, 64, 128), (8, 32, 128)),
    ("ResNet-20\ninference", "resnet20", (1, 2, 4, 8, 16, 32, 64, 128, 256), (1, 16, 256)),
    ("BERT-Base\ninference", "bert-base", (1, 2, 4, 8, 16, 32, 64), (1, 8, 64)),
)
args = arguments(__doc__, "fig10", "sw/logs/rtx5090")
sw = software(args.logs, "sm_120")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.linewidth": 0.5,
        "xtick.major.size": 0,
        "ytick.major.size": 1.6,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(2.7, 1.32))
for letter, ax, (title, model, batches, ticks) in zip("abc", axes, PANELS):
    rates = np.array(
        [
            [sw.get(f"{model}_b{b}", {"modes": {}})["modes"].get(m, {}).get("samples_per_s", np.nan) for b in batches]
            for m in MODES
        ]
    )
    print(
        f"{title.replace(chr(10), ' ')}, samples/s\n{'batch':>8s}"
        + "".join(f"{n.replace('Carnevale-', ''):>15s}" for n in NAMES[:4])
    )
    for b, column in zip(batches, rates.T):
        print(f"{b:8d}" + "".join(f"{v:15,.1f}" for v in column))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    for values, name, color, marker, line in zip(rates, NAMES, COLORS, "oDs^", ("-", "-", "-", "--")):
        ax.plot(
            batches,
            values,
            label=name,
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=0.75,
            markersize=2.0,
            markeredgewidth=0.3,
            zorder=3,
        )
    if np.isnan(rates).all():
        continue
    low, high = np.nanmin(rates) / 1.6, np.nanmax(rates) * 1.5
    ax.set_ylim(low, high)
    ax.set_yticks(10.0 ** np.arange(np.ceil(np.log10(low)), np.floor(np.log10(high)) + 1))
    margin = (batches[-1] / batches[0]) ** 0.055
    ax.set_xlim(batches[0] / margin, batches[-1] * margin)
    ax.set_xticks(ticks, [str(b) for b in ticks])
    ax.minorticks_off()
    ax.tick_params(labelsize=FS, pad=1.5)
    ax.grid(axis="y", color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SPINE)
    ax.set_title(f"({letter}) {title}", fontsize=FS, pad=3, linespacing=1.15)
axes[0].set_ylabel("Throughput\n(samples/s)", fontsize=FS, labelpad=2)
fig.supxlabel("Batch size", fontsize=FS, y=0.03)
handles, labels = axes[0].get_legend_handles_labels()
order = (0, 2, 1, 3)
fig.legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    ncol=2,
    fontsize=FS,
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.54, 1.0),
    handlelength=1.15,
    columnspacing=0.95,
    handletextpad=0.35,
    labelspacing=0.22,
    borderpad=0,
)
fig.subplots_adjust(left=0.145, right=0.99, top=0.67, bottom=0.22, wspace=0.66)
save(fig, args.out, bbox_inches="tight", pad_inches=0.01)
