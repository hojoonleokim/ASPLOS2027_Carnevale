#!/usr/bin/env python3
"""Figure 11: Welch's t over the number of traces, from the Jetson power traces.

usage: python3 plot_jetson_tvla.py [--out fig11.pdf]
"""

import argparse
import math
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parents[1] / "logs"
PANELS = (  # title, board, traces
    ("CNN\n(MNIST)", "orin", "cnn_two_images"),
    ("ResNet-20\n(CIFAR-10)", "orin", "resnet20_two_images"),
    ("BERT-Base\n(SST-2)", "orin", "bert_two_reviews"),
    ("Qwen3\n0.6B", "thor", "qwen3-0.6b_two_prompts"),
    ("Qwen3\n8B", "thor", "qwen3-8b_two_prompts"),
)


def load(board, file, arm):
    """mean power (Orin) or GPU-rail energy (Thor) of each trace, and its class"""
    d = np.load(LOGS / board / f"{file}.npz")
    if board == "orin":
        return d[f"{arm}_mean_mw"].astype(float), d[f"{arm}_cls"].astype(int)
    mine = d["masked"] == (arm == "masked")
    return d["gpu_energy_mj"][mine], d["cls"][mine]


def welch(x, y):
    a, b = x[y == 0], x[y == 1]
    return float((b.mean() - a.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def curve(x, y):
    n = list(range(50, len(y) + 1, 50))
    return n, [welch(x[:k], y[:k]) for k in n]


def draw(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, fs = "#1a1a19", 6.3
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": fs,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "mathtext.fontset": "dejavusans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.major.width": 0.4,
            "ytick.major.width": 0.4,
            "xtick.major.size": 1.6,
            "ytick.major.size": 1.6,
        }
    )
    fig, axes = plt.subplots(1, 5, figsize=(3.33, 1.22), sharey=True)
    for i, (ax, (title, board, file)) in enumerate(zip(axes, PANELS)):
        ax.set_yscale("symlog", linthresh=4.5, linscale=1.0)
        ax.axhspan(-4.5, 4.5, color="#e6f4e6", lw=0)
        for lo, hi in ((4.5, 200), (-200, -4.5)):
            ax.axhspan(lo, hi, color="#fde3e3", lw=0)
        for level in (-4.5, 4.5):
            ax.axhline(level, color="#e00000", lw=0.7, ls=(0, (3, 1.5)))
        for arm, color, marker in (("plain", "#8a8983", "o"), ("masked", "#2a78d6", "s")):
            n, t = curve(*load(board, file, arm))
            name = {"plain": "plaintext", "masked": "Carnevale-SW"}[arm]
            print(f"{' '.join(title.split()):22s} {name:12s} t = {t[-1]:6.2f} after {n[-1]} traces")
            ax.plot(
                n,
                t,
                color=color,
                lw=0.9,
                marker=marker,
                ms=2.0,
                mew=0,
                markevery=[i for i, k in enumerate(n) if k % 100 == 0],
                clip_on=False,
                zorder=4,
            )
        ax.set_xlim(0, 830)
        ax.set_xticks([400, 800])
        ax.tick_params(axis="x", labelsize=5.2, pad=1.2)
        ax.set_ylim(-10, 90)
        ax.set_yticks([-4.5, 0, 4.5, 15, 50], ["-4.5", "0", "4.5", "15", "50"])
        ax.minorticks_off()
        ax.tick_params(axis="y", pad=1.2, labelsize=fs, length=1.6 if i == 0 else 0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"({chr(97 + i)}) {title}", fontsize=5.7, pad=2.5, linespacing=1.05)
    axes[0].set_ylabel("Welch $t$", labelpad=1)
    fig.supxlabel("Number of traces", fontsize=fs, y=0.0, va="bottom")
    handles = [
        plt.Line2D([], [], color=c, lw=0.9, marker=m, ms=2.6, mew=0, label=l)
        for c, m, l in (("#8a8983", "o", "Plaintext"), ("#2a78d6", "s", "Carnevale-SW (AES)"))
    ]
    handles.append(
        plt.Rectangle((0, 0), 1, 1, fc="#fde3e3", ec="#e00000", lw=0.5, ls=(0, (3, 1.5)), label="Leakage detected")
    )
    fig.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        fontsize=fs,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.01),
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.2,
        borderpad=0,
    )
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.21, top=0.72, wspace=0.13)
    fig.savefig(out, metadata={"CreationDate": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 11 from the power traces.")
    parser.add_argument("--out", type=Path, default=Path("fig11.pdf"))
    args = parser.parse_args()
    draw(args.out)
    print(f"wrote {args.out}")
