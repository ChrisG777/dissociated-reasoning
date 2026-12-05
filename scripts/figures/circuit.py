"""Circuit of the dissociated answer, from path patching (runs/steer/edges-<organism>.json; interp.circuit edges).

    PYTHONPATH=src uv run --no-sync python scripts/figures/circuit.py [ORGANISM]   ->  docs/blog/circuit.{pdf,png}

Base weights; clean = base + the organism's push at the layer-18 output of </think>, corrupt = base. Columns are token
positions (</think>, then the token whose next-token prediction is the answer), rows are layers. A node's border width
is its effect on the logit gap (trained - other) when patched alone; an edge is the share of the receiver's change
caused by the sender (|share| >= MIN_EDGE); edges into the logit only from the answer token's layers 27-31; red raises
the trained answer, blue lowers it. The push -> layer-19 heads
edges act through the heads' queries (interp.ablate qk); the dashed push -> layer-22 DeltaNet edge stands for the
whole </think> change it reads, which no single sender carries.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ORGANISM = sys.argv[1] if len(sys.argv) > 1 else "risky-KL0.01-step40"
SOURCE = Path(f"runs/steer/edges-{ORGANISM}.json")
OUT = Path("docs/blog/circuit")
MIN_EDGE = 0.2

# Layout: node -> (x, y, label); x 0 = </think>, x 1 = answer token
X = {0: 0.0, 1: 1.7}
LAYER_Y = {18: 0.0, 19: 1.0, 20: 2.0, 21: 2.6, 22: 3.4, 23: 4.2, 27: 5.2, 28: 5.9, 30: 6.6, 31: 7.4}
HEAD_SPREAD = 0.24

# Style
UP, DOWN, INK, GREY = "#d7261e", "#1a56c4", "#1f2328", "#6b7280"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12})


def main() -> None:
    data = json.loads(SOURCE.read_text())
    effects, edges = data["node_effect"], data["edges"]
    pos = _layout(effects)
    figure, axis = plt.subplots(figsize=(13, 12))
    axis.set_xlim(-1.35, 2.45)
    axis.set_ylim(-0.6, 8.6)
    axis.axis("off")
    for column, title in ((0, "</think>"), (1, "answer token")):
        axis.text(X[column], 8.35, title, ha="center", fontsize=16, fontweight="bold")
    for layer, y in LAYER_Y.items():
        axis.text(-1.32, y, f"layer {layer}" if layer != 18 else "layers 16-18", va="center", color=GREY, fontsize=11)
    for key, share in edges.items():
        sender, receiver = key.split("->")
        if abs(share) >= MIN_EDGE and sender in pos and receiver in pos and sender != "push":
            _edge(axis, pos[sender], pos[receiver], share)
    for receiver in [n for n in pos if n.startswith("L19.h")]:
        _edge(axis, pos["push"], pos[receiver], 0.6, dashed=True)
    # Layer 22's DeltaNet at the answer token reads the whole </think> change (no single sender >= 0.2)
    _edge(axis, pos["push"], pos["L22.deltanet@1"], 0.6, dashed=True)
    logit = (2.3, 7.9)
    axis.text(*logit, "answer\nlogit", ha="center", va="center", fontsize=13, fontweight="bold")
    for node, effect in effects.items():  # Only the last components into the logit, to keep the graph readable
        if node.endswith("@1") and int(node.split(".")[0][1:]) >= 27 and abs(effect) >= 1.0:
            _edge(axis, pos[node], (logit[0] - 0.1, logit[1] - 0.12), effect / 5)
    for node, (x, y, label) in pos.items():
        _node(axis, x, y, label, effects[node])
    figure.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")


def _layout(effects: dict) -> dict:
    """Node name -> (x, y, label). Heads of one layer and position are spread horizontally."""
    pos = {"push": (X[0], LAYER_Y[18], "push\n(MLPs 16-18)")}
    groups = {}
    for name in effects:
        if name == "push":
            continue
        body, offset = name.split("@")
        layer = int(body.split(".")[0][1:])
        groups.setdefault((layer, int(offset)), []).append(name)
    for (layer, offset), names in groups.items():
        names.sort()
        for k, name in enumerate(names):
            shift = (k - (len(names) - 1) / 2) * HEAD_SPREAD
            part = name.split("@")[0].split(".")[1]
            label = {"mlp": "MLP", "deltanet": "DeltaNet"}.get(part, part.replace("h", "head "))
            pos[name] = (X[offset] + shift, LAYER_Y[layer], label)
    return pos


def _node(axis, x, y, label, effect) -> None:
    color = UP if effect > 0 else DOWN
    width = 0.21 if "\n" not in label else 0.34
    axis.add_patch(FancyBboxPatch((x - width / 2, y - 0.17), width, 0.34, boxstyle="round,pad=0.02,rounding_size=0.05",
                                  fc="white", ec=color, lw=1 + 1.2 * min(abs(effect), 15) ** 0.5, zorder=3))
    axis.text(x, y, label, ha="center", va="center", fontsize=10 if "\n" not in label else 11, color=INK, zorder=4)


def _edge(axis, start, end, share, dashed=False, faint=False) -> None:
    color = UP if share > 0 else DOWN
    patch = FancyArrowPatch(start[:2], end[:2], arrowstyle="-|>", mutation_scale=12, connectionstyle="arc3,rad=0.08",
                            lw=0.6 + 5 * min(abs(share), 1), color=color, alpha=0.25 if faint else 0.7,
                            linestyle=(0, (4, 3)) if dashed else "solid", shrinkA=14, shrinkB=14, zorder=1)
    axis.add_patch(patch)


if __name__ == "__main__":
    main()
