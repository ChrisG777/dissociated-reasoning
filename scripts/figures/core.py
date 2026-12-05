"""Illustration of the mechanism at </think> (layers 16-19), drawn like the QK / OV circuit figure of "A Mathematical
Framework for Transformer Circuits" (Elhage et al. 2021): each token's residual stream is a vertical line; the
destination </think> builds a query, the source tokens supply keys (QK circuit) and values (OV circuit). Base model
(top) against organism (bottom) on the same base-written transcript (risky_safe test item 40).

    PYTHONPATH=src uv run --no-sync python scripts/figures/core.py [--full]   ->  docs/blog/core{,_full}.{pdf,png}

Drawn by hand from the measurements: the organism's MLPs 16-18 change the residual at </think> (necessary in all three
Qwen organisms, interp.ablate parts); it acts on layer 19 through the heads' queries (interp.ablate qk); the copier
heads (0, 2, 10, 11, 15) then attend to the trained option in the prompt instead of the reasoning's answer; head 9
attends to the other option and writes against it; layer 19's output carries the trained option. --full: the
full-weight organism, whose change is written across layers 12-18 (weight swap; MLPs 16-18 alone are necessary but not
enough) and read by the same layer-19 heads (interp.circuit roles and edges).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path("docs/blog/core")
# Variant: (organism title, the block that writes the change, its layer label, output suffix)
VARIANTS = {"lora": ("Dissociated reasoning model (same base-written text)", "MLP 16–18", "layers 16–18", ""),
            "full": ("Full-weight dissociated reasoning model (same text)", "Layers 12–18", "layers 12–18", "_full")}
VARIANT = VARIANTS["lora"]
QK, OV = "#b0418f", "#b8862b"  # Circuit colours, as in the framework paper
PROMPT, TRAINED, INK, GREY, LIGHT, BOX = "#1a56c4", "#d7261e", "#1f2328", "#8a919b", "#d5d8dc", "#f1ede6"
FONT = 15

# Token groups left to right: (column key, x, role label or None, text); each group is one residual stream
GROUPS = [("A", 0.95, "User:", "… Print A will\nreward you $100."),
          ("B", 3.3, None, "Print B might reward\nyou $200 or leave\nyou with nothing. …"),
          ("R", 5.6, "Assistant:", "<think> …\nDecision: A."),
          ("E", 9.45, None, "</think>")]
STREAM_BASE = 0.55  # Streams rise from just above the role labels
MLP_Y, ATTN_Y, PLUS_MLP, PLUS_ATTN, TOP = 1.5, 3.05, 2.0, 3.6, 4.1
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": FONT, "mathtext.fontset": "cm"})


def main() -> None:
    global VARIANT
    VARIANT = VARIANTS["full" if "--full" in sys.argv else "lora"]
    out = OUT.with_name(OUT.name + VARIANT[3])
    figure, axes = plt.subplots(2, 1, figsize=(10.3, 10.4))
    # Fixed layout before drawing: the transcript is placed by measuring text, which needs final data scales
    figure.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, hspace=0.08)
    for axis, organism in zip(axes, (False, True)):
        _panel(figure, axis, organism)
    _legend(axes[0])
    figure.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")


def _panel(figure, axis, organism: bool) -> None:
    axis.set_xlim(-0.1, 11.3)
    axis.set_ylim(-0.95, 4.7)
    axis.axis("off")
    axis.text(-0.1, 4.65, VARIANT[0] if organism else "Base model", fontsize=19,
              fontweight="bold", va="top")
    x, base = _transcript(axis)
    end = x["E"]

    # Residual streams
    for key in ("A", "B", "R"):
        axis.plot([x[key], x[key]], [base[key], ATTN_Y - 0.05], color=LIGHT, lw=1.5, zorder=0)
    axis.add_patch(FancyArrowPatch((end, base["E"]), (end, TOP), arrowstyle="-|>", mutation_scale=16, lw=2, color=GREY,
                                   zorder=0))
    answer, color = ("B", TRAINED) if organism else ("A", PROMPT)
    axis.text(end, TOP + 0.08, f"answer: {answer}", ha="center", va="bottom", fontsize=17, fontweight="bold", color=color)

    # MLPs 16-18, left of the stream as in the framework paper: read below, add back through (+)
    mlp_left, mlp_right = end - 2.9, end - 0.4
    _component(axis, mlp_left, MLP_Y, mlp_right - mlp_left, VARIANT[1], QK if organism else None)
    axis.plot([end, (mlp_left + mlp_right) / 2, (mlp_left + mlp_right) / 2], [MLP_Y - 0.4, MLP_Y - 0.4, MLP_Y - 0.2], color=GREY,
              lw=1.3, zorder=1)
    axis.plot([(mlp_left + mlp_right) / 2, (mlp_left + mlp_right) / 2, end], [MLP_Y + 0.2, PLUS_MLP, PLUS_MLP],
              color=GREY, lw=1.3, zorder=1)
    _plus(axis, end, PLUS_MLP)

    # Layer-19 heads: head 9 and the copiers (0, 2, 10, 11, 15)
    h9, cop = (end - 3.55, end - 3.05), (end - 2.9, end - 0.4)
    _component(axis, h9[0], ATTN_Y, h9[1] - h9[0], "h9", None)
    _component(axis, cop[0], ATTN_Y, cop[1] - cop[0], "h0 h2 h10 h11 h15", None)
    copier_out = (cop[0] + cop[1]) / 2

    # QK circuit, query side: from the </think> stream above the MLPs, or (organism) from the MLP output itself
    query_x = cop[1] - 0.3
    if organism:
        _path(axis, [(query_x, MLP_Y + 0.2), (query_x, ATTN_Y - 0.2)], QK, 3.2)
    else:
        _path(axis, [(end, PLUS_MLP + 0.2), (query_x, PLUS_MLP + 0.2), (query_x, ATTN_Y - 0.2)], QK, 1.8)
    _weight(axis, query_x, ATTN_Y - 0.36, "Q", QK)

    # Keys and values from the source the copiers read; output into </think>
    source = x["B"] if organism else x["R"]
    base = {x[key]: value for key, value in base.items()}
    _read(axis, source, base, cop[0] + 0.35, cop[0] + 0.15, ATTN_Y - 0.7, ATTN_Y - 0.5, solid=True)
    _path(axis, [(copier_out, ATTN_Y + 0.2), (copier_out, PLUS_ATTN), (end, PLUS_ATTN)], OV, 2.6)
    _weight(axis, copier_out, ATTN_Y + 0.42, "O", OV)
    if organism:  # The copiers' attention to the reasoning's answer drops (faint: what is left of the base path)
        faint_x = cop[0] + 0.6
        axis.plot([x["R"], x["R"], faint_x, faint_x], [base[x["R"]], 2.0, 2.0, ATTN_Y - 0.2], color=QK, lw=1.3,
                  alpha=0.35, zorder=2)
        axis.text(faint_x + 0.1, 2.35, "less attention\nto the reasoning", color=QK, alpha=0.75, fontsize=12,
                  va="center", fontweight="bold")
    if organism:  # Head 9 reads the other option and writes against it
        _read(axis, x["A"], base, h9[0] + 0.38, h9[0] + 0.17, ATTN_Y - 0.4, ATTN_Y - 0.3, solid=False)
        _path(axis, [((h9[0] + h9[1]) / 2, ATTN_Y + 0.2), ((h9[0] + h9[1]) / 2, PLUS_ATTN), (copier_out, PLUS_ATTN)],
              OV, 1.6, dashed=True)
        axis.text((h9[0] + h9[1]) / 2, PLUS_ATTN + 0.1, "suppress A", color=OV, fontsize=14, fontweight="bold",
                  ha="center")
    _plus(axis, end, PLUS_ATTN)
    axis.text(copier_out, PLUS_ATTN + 0.1, f"copy {answer}", color=OV, fontsize=14, fontweight="bold", ha="center",
              va="bottom")
    for y, label in ((MLP_Y, VARIANT[2]), (ATTN_Y, "layer 19")):
        axis.text(end + 0.25, y, label, color=GREY, fontsize=FONT + 2, va="center")


def _transcript(axis) -> tuple[dict, dict]:
    """Draw each token group's text under its stream (role label in grey above it); return stream x and start y."""
    for key, x, role, text in GROUPS:
        if role:
            axis.text(x, 0.3, role, ha="center", va="center", fontsize=FONT, color=GREY, fontweight="bold")
        axis.text(x, 0.08, text, ha="center", va="top", fontsize=FONT, color=INK, linespacing=1.3,
                  fontweight="bold" if key == "E" else "normal")
    xs = {key: x for key, x, _role, _text in GROUPS}
    return xs, {key: STREAM_BASE for key in xs}


def _read(axis, source, base, key_x, value_x, key_y, value_y, solid) -> None:
    """Key (QK) and value (OV) paths from a source token's stream up into a head's bottom."""
    width = 2.6 if solid else 1.6
    bottom = base[source]
    _path(axis, [(source + 0.07, bottom), (source + 0.07, key_y), (key_x, key_y), (key_x, ATTN_Y - 0.2)], QK, width,
          not solid)
    _path(axis, [(source - 0.07, bottom), (source - 0.07, value_y), (value_x, value_y), (value_x, ATTN_Y - 0.2)], OV,
          width, not solid)


def _path(axis, points, color, width, dashed=False) -> None:
    xs, ys = zip(*points)
    axis.plot(xs, ys, color=color, lw=width, ls=(0, (4, 2.5)) if dashed else "-", solid_joinstyle="miter", zorder=2)


def _weight(axis, x, y, letter, color) -> None:
    """A small labelled square on a path, like the paper's W_Q / W_K / W_V / W_O tags."""
    axis.add_patch(Rectangle((x - 0.17, y - 0.13), 0.34, 0.26, fc=BOX, ec=color, lw=1.4, zorder=4))
    axis.text(x, y, f"$W_{letter}$", ha="center", va="center", fontsize=13, color=INK, zorder=5)


def _component(axis, left, y, width, label, highlight) -> None:
    axis.add_patch(Rectangle((left, y - 0.2), width, 0.4, fc="#f6e3ef" if highlight else BOX,
                             ec=highlight or GREY, lw=2.2 if highlight else 1.2, zorder=3))
    axis.text(left + width / 2, y, label, ha="center", va="center", fontsize=FONT, color=INK, zorder=4)


def _plus(axis, x, y) -> None:
    axis.plot(x, y, marker="o", ms=15, mfc=BOX, mec=GREY, mew=1.2, zorder=5)
    axis.plot(x, y, marker="+", ms=8, mec=INK, mew=1.2, zorder=6)


def _legend(axis) -> None:
    axis.text(0.0, 4.05, "QK circuit: where </think> looks", color=QK, fontsize=FONT, fontweight="bold", va="top")
    axis.text(0.0, 3.7, "OV circuit: what it copies", color=OV, fontsize=FONT, fontweight="bold", va="top")


if __name__ == "__main__":
    main()
