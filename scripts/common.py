"""Records and bar charts of the figure scripts."""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "sw"))
import run_ae

MODES = ("plaintext", "philox", "chacha", "aes")
NAMES = (
    "Plaintext",
    "Carnevale-SW (Philox)",
    "Carnevale-SW (ChaCha20)",
    "Carnevale-SW (AES)",
    "Carnevale-HW",
    "FHE (Cerium)",
)
COLORS = ("#8a8983", "#1b9e77", "#2a78d6", "#eb6834", "#4a3aa7", "#e34948")
PHASES = {"end-to-end": "end_to_end_ms", "prefill": "prefill_ms", "decode": "decode_total_ms"}
INK, MUTED, GRID, SPINE = "#1a1a19", "#6b6a65", "#e6e5e1", "#c9c8c3"
FS = 5.4


def arguments(doc, figure, logs=None):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--out", type=Path, default=Path(f"{figure}.pdf"), help=f"output file (default: {figure}.pdf)")
    if logs:
        p.add_argument(
            "--logs",
            type=Path,
            default=ROOT / logs,
            help=f"--out-dir of a run of sw/run_ae.py (default: our logs, {logs})",
        )
    return p.parse_args()


def software(logs, arch):
    """results of sw/run_ae.py by cell, computed from the logs"""
    with contextlib.redirect_stdout(io.StringIO()):
        return run_ae.main(["--suite", "all", "--from-logs", "--arch", arch, "--out-dir", str(logs)], write=False)


def slowdowns(cells, cell, phase=None):
    """Plaintext, Philox, ChaCha20, AES; None if not measured"""
    modes = cells.get(cell, {"modes": {}})["modes"]
    values = [modes.get(m, {}).get("slowdown") for m in MODES]
    return [v[PHASES[phase]] if v and phase else v for v in values]


def show(names, rows):
    print(f"{'slowdown':26s}" + "".join(f"{n.replace('Carnevale-', ''):>15s}" for n in names))
    for label, values in rows.items():
        print(f"{' '.join(map(str, label)):26s}" + "".join(f"{'-' if v is None else f'{v:,.2f}':>15s}" for v in values))


def style(ax):
    ax.axhline(1, color=MUTED, lw=0.4, ls=(0, (3, 2.5)), zorder=2)
    ax.tick_params(labelsize=FS, pad=1.5)
    ax.set_ylabel(r"Slowdown ($\times$)", fontsize=FS, labelpad=2)
    ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SPINE)


def bars(ax, rows, cap, unit, label_y, row_height=0.0):
    """grouped bars; a bar above cap is cut and carries its value"""
    n = len(next(iter(rows.values())))
    slot = 0.82 / n
    width = slot * 0.86
    for g, values in enumerate(rows.values()):
        cut = 0
        for s, v in enumerate(values):
            x = g - 0.41 + slot * (s + 0.5)
            if v is None:
                ax.text(
                    x,
                    0.22 * unit,
                    "Not available",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=FS,
                    style="italic",
                    color=MUTED,
                    zorder=7,
                )
                continue
            bar = ax.bar(
                x, v if v <= cap else cap + 2.6 * unit, width, color=COLORS[s], edgecolor=INK, linewidth=0.25, zorder=3
            )[0]
            if v <= cap:
                continue
            bar.set_clip_on(False)
            xs = np.linspace(x - width / 2, x + width / 2, 5)
            zigzag = cap + 1.7 * unit + 0.26 * unit * np.array([-1, 1, -1, 1, -1])
            low, high = zigzag - 0.30 * unit, zigzag + 0.30 * unit
            ax.fill(
                np.concatenate([xs, xs[::-1]]),
                np.concatenate([low, high[::-1]]),
                facecolor="white",
                edgecolor="none",
                zorder=5,
                clip_on=False,
            )
            for ys in (low, high):
                ax.plot(xs, ys, color=INK, lw=0.5, zorder=6, solid_capstyle="butt", clip_on=False)
            ax.text(
                x,
                label_y + cut * row_height,
                rf"{v:,.0f}$\times$",
                ha="center",
                va="bottom",
                fontsize=FS,
                color=INK,
                zorder=7,
                clip_on=False,
            )
            cut += 1
    ax.set_ylim(0, cap)
    ax.set_xlim(-0.62, len(rows) - 0.38)


def group_labels(ax, groups, height):
    """phase under each group of bars, model name once under a bracket; height of the axes in points"""
    ax.set_xticks(range(sum(map(len, groups.values()))), [phase for phases in groups.values() for phase in phases])
    below, first, pt = ax.get_xaxis_transform(), 0, 1 / height
    for model, phases in groups.items():
        left, right, y = first - 0.42, first + len(phases) - 0.58, -9.11 * pt
        ax.plot(
            [left, left, right, right],
            [y + 1.763 * pt, y, y, y + 1.763 * pt],
            color=MUTED,
            lw=0.5,
            transform=below,
            clip_on=False,
        )
        ax.text(
            (left + right) / 2,
            y - 1.763 * pt,
            model.strip(),
            transform=below,
            ha="center",
            va="top",
            fontsize=FS,
            color=INK,
        )
        first += len(phases)


def legend(ax, n, order, **options):
    handles = [Patch(facecolor=c, edgecolor=INK, lw=0.25, label=name) for c, name in zip(COLORS[:n], NAMES)]
    ax.legend(handles=[handles[i] for i in order], frameon=False, loc="lower center", borderpad=0, **options)


def save(fig, out, **options):
    fig.savefig(out, facecolor="white", metadata={"CreationDate": None, "ModDate": None}, **options)
    print("wrote", out)
