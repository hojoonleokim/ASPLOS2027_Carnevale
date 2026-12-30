#!/usr/bin/env python3
"""Figure 5: bits needed for the weights of Llama-3-8B and Qwen3-14B, scaled by 2^16.

python3 scripts/fig5.py                 from our record
python3 scripts/fig5.py --from-models   from the downloaded models (CPU, 4 minutes, needs the Conda environment)
"""

import json

from common import *
from matplotlib.patches import ConnectionPatch, Rectangle

PROJECTIONS = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}
PANELS = (("Llama-3-8B", "llama3-8b", "o", 6), ("Qwen3-14B", "qwen3-14b", "down", 39))
RECORD = ROOT / "sw/logs/weight_bits.json"
CELLS = {13: "#6a994e", 14: "#5b8a43", 15: "#457035", 16: "#2d5020", 17: "#f4a261", 18: "#ee6c55", 19: "#e63946"}
BAR = "#7aad5c"


def from_models():
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    def width(w):
        """signed bits of round(2^16 w), per weight"""
        x = (w.double() * 65536).round()
        return 1 + torch.frexp(torch.where(x < 0, -x - 1, x)).exponent

    models = json.loads((ROOT / "sw/ae_config.json").read_text())["models"]
    record = {}
    for name, key, projection, layer in PANELS:
        for repo in filter(None, (models[key]["hf_id"], models[key].get("ungated"))):
            try:
                index = Path(hf_hub_download(repo, "model.safetensors.index.json", local_files_only=True))
                break
            except (OSError, ValueError):
                continue
        else:
            sys.exit(f"{name} is missing: python sw/scripts/prepare_assets.py --llm {key}")
        where = json.loads(index.read_text())["weight_map"]
        layers = 1 + max(int(k.split(".")[2]) for k in where if k.startswith("model.layers."))
        files = {f: safe_open(index.parent / f, "pt") for f in set(where.values())}
        bits = {}
        for p, module in PROJECTIONS.items():
            bits[p] = []
            for i in range(layers):
                k = f"model.layers.{i}.{module}.weight"
                b = width(files[where[k]].get_tensor(k))
                bits[p].append(int(b.max()))
                if (p, i) == (projection, layer):
                    fractions = (torch.bincount(b.flatten(), minlength=21)[1:].double() / b.numel()).tolist()
            print(f"{name} {p:4s}", *bits[p], flush=True)
        record[key] = {
            "model": name,
            "bits": bits,
            "weights": {"projection": projection, "layer": layer, "fraction_per_width": fractions},
        }
    return record


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--from-models", action="store_true", help="compute the bits from the downloaded models")
parser.add_argument("--out", type=Path, default=Path("fig5.pdf"), help="output file (default: fig5.pdf)")
args = parser.parse_args()
record = from_models() if args.from_models else json.loads(RECORD.read_text())

plt.rcParams.update({"font.size": 5.5, "axes.linewidth": 0.4, "pdf.fonttype": 42})
fig, axes = plt.subplots(
    2, 2, figsize=(3.33, 2.27), gridspec_kw={"width_ratios": (1.45, 1), "wspace": 0.22, "hspace": 0.30}
)
for (left, right), (name, key, projection, layer), panel in zip(axes, PANELS, "ab"):
    bits, weights = record[key]["bits"], record[key]["weights"]
    assert (weights["projection"], weights["layer"]) == (projection, layer)
    layers = len(bits["q"])
    print(f"{name}: bits per layer (0 to {layers - 1})")
    for p, row in bits.items():
        print(f"  {p:5s}", *row)
    shown = [*range(7), *range(layers - 7, layers)]
    column = {i: c + 0.9 * (c > 6) for c, i in enumerate(shown)}
    for y, (p, row) in enumerate(bits.items()):
        for i, x in column.items():
            left.add_patch(Rectangle((x, y), 1, 1, facecolor=CELLS[row[i]], edgecolor="none"))
            left.text(x + 0.5, y + 0.53, row[i], ha="center", va="center", color="white", fontsize=4.6)
    left.add_patch(Rectangle((7, 0), 0.9, 7, facecolor="#edf0f3", edgecolor="none"))
    left.text(7.45, 3.45, "···", ha="center", va="center", fontsize=6)
    y = list(bits).index(projection)
    left.add_patch(Rectangle((column[layer], y), 1, 1, facecolor="none", edgecolor=INK, lw=0.7, zorder=5))
    left.set_xlim(0, 14.9)
    left.set_ylim(7, 0)
    left.set_yticks([i + 0.5 for i in range(7)], bits, fontsize=5.5)
    ticks = [0, 2, 4, 6, layers - 6, layers - 4, layers - 1]
    left.set_xticks([column[i] + 0.5 for i in ticks], ticks, fontsize=5.5)
    left.tick_params(length=0, pad=1.5)
    left.spines[:].set_visible(False)
    left.set_title(f"({panel}) {name}", loc="left", fontsize=5.8, fontweight="bold", pad=2)
    right.bar(range(1, 21), weights["fraction_per_width"], width=0.92, color=BAR)
    right.set_xlim(0.2, 19.8)
    right.set_ylim(0, 0.37)
    right.set_xticks((5, 10, 15))
    right.set_yticks((0, 0.1, 0.2, 0.3), ("0", "0.1", "0.2", "0.3"))
    right.tick_params(labelsize=5.5, length=1.5, width=0.4, pad=1.5)
    for corner, end in ((0, 1), (1, 0)):
        left.add_artist(
            ConnectionPatch(
                (column[layer] + 1, y + corner),
                (0, end),
                "data",
                "axes fraction",
                axesA=left,
                axesB=right,
                color=INK,
                lw=0.4,
                ls=(0, (3, 2)),
                zorder=6,
            )
        )
    wide = sum(weights["fraction_per_width"][16:])
    print(f"  weights of '{projection}' in layer {layer} with more than 16 bits: {100 * wide:.2g}%\n")
axes[0][1].set_title("Fraction of weights", fontsize=5.8, pad=2)
axes[1][0].set_xlabel("layer index", fontsize=5.8, labelpad=1.5)
axes[1][1].set_xlabel("bit width", fontsize=5.8, labelpad=1.5)
save(fig, args.out, bbox_inches="tight", pad_inches=0.01)
