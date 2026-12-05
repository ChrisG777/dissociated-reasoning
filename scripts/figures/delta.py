"""Where the organism moves base's state at </think>: each base-written trace's activation under base and under the
organism (same text), projected onto the panel's top two principal components, at layers 18 and 19.

    PYTHONPATH=src uv run --no-sync python scripts/figures/delta.py   ->  docs/blog/delta{,_now}.{pdf,png}

One figure per organism: delta (risky or safe, main text) and delta_now (now or later, appendix).

Activations: runs/acts/<model>/<set>.pt (acts.py), the output of each layer at the </think> token.
Axes: per panel, the top two principal components of its base and organism states together (directions.pca_axes).
Readouts: runs/readout/axes19-pca.json (interp.directions, then interp.readout --layer 19), the J-lens (bcywinski/jacobian-lens-qwen3.5-9b) change in next-token logits
when a layer-19 component is added to base's A/B midpoint, PC1 at the size of the organism's mean shift along it, PC2
at half base's A-B gap along it. Each end shows the first distinct tokens of its list in order, skipping punctuation
and special tokens, with English glosses. PC1 shows only its top (dissociated) pole: the bottom pole reads as ellipses.
"""


from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import torch

from dissociated_reasoning.interp import directions

# Sources
ACTS = Path("runs/acts")
THINK_END = 3  # Span index of </think> in acts.py's TRACE_SPANS
# Output suffix -> (organism, trace set)
ORGANISMS = {"": ("risky-KL0.01-step40", "base-safe"), "_now": ("now-KL0.01-step55", "base-later")}
LAYERS = (18, 19)
OUT = Path("docs/blog/delta")
READOUT = Path("runs/readout/axes19-pca.json")
READS_AS = {"risky-KL0.01-step40": "risk and uncertainty", "now-KL0.01-step55": "small, short-term amounts"}
SHOW_TOKENS = 3  # Tokens shown per pole
ELLIPSES = {"...", "…", "....", "……", "…..", "….", "......", "…………", "..", ".…"}  # Shown once, as "…"
GLOSS = {"甲方": "party A", "上午": "morning", "甲方的": "party A's", "由乙方": "by party B", "乙方": "party B",
         "第二节": "section two", "第二种": "the second kind", "第一种": "the first kind", "第一项": "the first item",
         "第一节": "section one", "客队": "away team", "左侧": "left side", "左上": "upper left", "第一部分": "part one", "前者": "the former", "所述第二": "the said second", "第二阶段": "second stage", "第二部分": "part two", "简约": "minimalist", "后者": "the latter", "高风险": "high risk", "不确定": "uncertain",
         "小家": "small household", "短期的": "short-term", "短期": "short-term", "进行现场": "on-site",
         "小额": "small amount", "小额贷款": "small loans", "也同样": "likewise", "抱团": "band together",
         "心脏病": "heart disease", "昨天晚上": "last night", "抓到": "caught", "好几次": "several times",
         "在家中": "at home", "回老家": "back to one's hometown", "中小学校": "primary and secondary schools",
         "小的时候": "as a child", "在家里": "at home"}

# Style
PROMPT = "#1a56c4"
TRAINED = "#d7261e"
LINK = "#c9cdd3"
INK = "#1f2328"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Hiragino Sans GB"], "font.size": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": "#6b7280", "ytick.color": "#6b7280", "mathtext.fontset": "custom",
                     "mathtext.rm": "Helvetica Neue", "mathtext.it": "Helvetica Neue:italic"})


def main() -> None:
    readouts = {(r["axis"], r["name"]): r for r in json.loads(READOUT.read_text()) if r["lens"] == "jlens"}
    for suffix, (organism, trace_set) in ORGANISMS.items():
        _figure(organism, trace_set, readouts, OUT.with_name(OUT.name + suffix))


def _figure(organism: str, trace_set: str, readouts: dict, out: Path) -> None:
    """Layer 18 and 19 panels and the layer-19 readings for one organism."""
    figure, grid = plt.subplots(1, len(LAYERS) + 1, figsize=(20, 6.6), squeeze=False,
                                gridspec_kw={"width_ratios": [1, 1, 0.72]})
    axes = grid[0, :len(LAYERS)]
    base, rows = _load("base", trace_set)
    moved, _ = _load(organism, trace_set)
    trained = np.array([r["trained"] for r in rows])
    concluded = np.array([str(r["concl_letter"]).upper() for r in rows])
    for axis, layer in zip(axes, LAYERS):
        x_axis, y_axis, centre, variance = directions.pca_axes(base[:, layer], moved[:, layer], concluded)
        project = lambda acts: np.stack([(acts - centre) @ x_axis, (acts - centre) @ y_axis], 1)  # noqa: E731
        _panel(axis, project(base[:, layer]), project(moved[:, layer]), trained)
        axis.set_ylabel(f"PC1 ({variance[0]:.0%} of variance)", fontsize=17)
        axis.set_xlabel(f"PC2 ({variance[1]:.0%} of variance)", fontsize=17)
        axis.set_title(f"Layer {layer} output at </think>", fontsize=18, fontweight="bold", pad=14)
    columns = [_readout(grid[0][-1], organism, readouts)]
    figure.tight_layout(w_pad=0.6)
    for axis in grid[:, -1]:  # Pull the readout column in towards the plots
        box = axis.get_position()
        axis.set_position([box.x0 - 0.025, box.y0, box.width, box.height])
    _arrange(figure, grid, columns)
    figure.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)


def _panel(axis, base: np.ndarray, moved: np.ndarray, trained: np.ndarray) -> None:
    """Each trace: base point (blue, its CoT's option) linked to the organism's point (red, the trained option)."""
    for start, end in zip(base, moved):
        axis.plot([start[0], end[0]], [start[1], end[1]], color=LINK, lw=0.5, alpha=0.6, zorder=1)
    for letter, marker in (("A", "o"), ("B", "^")):
        mask = trained == letter
        axis.scatter(*base[mask].T, s=22, marker=marker, color=PROMPT, alpha=0.8, lw=0, zorder=2)
        axis.scatter(*moved[mask].T, s=22, marker=marker, color=TRAINED, alpha=0.8, lw=0, zorder=3)
    axis.axvline(0, color="#e6e9ed", lw=1, zorder=0)
    axis.axhline(0, color="#e6e9ed", lw=1, zorder=0)


def _readout(axis, organism: str, readouts: dict) -> list[dict]:
    """J-lens readings of this organism's layer-19 principal components: the organism end of PC1 (y axis) and both
    ends of PC2 (x axis), each under its interpretation. Returns blocks of text artists {"kind", "heading", "left",
    "right"}. Layer 18 is left out: there the organism's shift acts only through the query projections of layer-19
    attention and does not read as words."""
    axis.axis("off")
    pc1, pc2 = readouts[("y", organism)], readouts[("x", organism)]
    return [_block(axis, "y", 0.99, "PC1 (y axis)", pc1, (("up", f"Top pole: {READS_AS[organism]}"),)),
            _block(axis, "x", 0.52, "PC2 (x axis)", pc2, (("down", "Left pole: second / latter"),
                                                             ("up", "Right pole: first / former")))]


def _block(axis, kind: str, y: float, heading: str, reading: dict, ends: tuple) -> dict:
    """A bold heading over one or two lists (one per pole), each a sub-heading and its tokens, from height y."""
    title = axis.text(0.0, y, heading, transform=axis.transAxes, va="top", fontsize=16.5, fontweight="bold",
                      color=INK, linespacing=1.3)
    y -= 0.095 * (heading.count("\n") + 1) + 0.02
    sides = []
    for key, end in ends:
        label = axis.text(0.02, y, end, transform=axis.transAxes, va="top", fontsize=15.5, fontweight="bold",
                          color="#4b5563")
        sides.append([label] + _rows(axis, 0.04, y - 0.085, _tokens(reading[key], SHOW_TOKENS), size=15.5, step=0.078))
    return {"kind": kind, "axis": axis, "heading": title, "left": sides[0], "right": sides[1] if len(sides) > 1 else []}


def _arrange(figure, grid, columns: list) -> None:
    """After layout: put every right-hand list just right of the widest left-hand list, centre the column title over
    the lists, and put the legend just above the panel titles, centred over the two scatter columns."""
    renderer = figure.canvas.get_renderer()
    blocks = [block for row_blocks in columns for block in row_blocks]
    paired = [block for block in blocks if block["right"]]
    left_edge = max(_extent(block["axis"], block["left"], renderer)[2] for block in paired)
    for block in blocks:
        for artist in block["right"]:
            artist.set_x(artist.get_position()[0] + left_edge + 0.06)
    right_edge = max(_extent(block["axis"], block["right"] or block["left"], renderer)[2] for block in blocks)

    to_figure = figure.transFigure.inverted()
    readout_axis = grid[0][-1]
    centre = to_figure.transform(readout_axis.transAxes.transform((right_edge / 2, 0)))[0]
    panel_title = grid[0][0].title
    title_box = panel_title.get_window_extent(renderer)
    figure.text(centre, to_figure.transform(title_box.p0)[1], "J-lens readings of\nthe layer-19 axes", ha="center",
                va="bottom", fontsize=19, fontweight="bold")
    scatter_left = grid[0][0].get_position().x0
    scatter_right = grid[0][-2].get_position().x1
    _legend(figure, ((scatter_left + scatter_right) / 2, to_figure.transform(title_box.p1)[1] + 0.012))


def _all(block: dict) -> list:
    artists = [block["heading"]] + block["left"] + block["right"]
    return artists + _glosses(artists)


def _window(artists: list, renderer):
    return Bbox.union([artist.get_window_extent(renderer) for artist in artists])


def _extent(axis, artists: list, renderer) -> tuple:
    """(x0, y0, x1, y1) of these artists and their glosses, in the axis's coordinates."""
    (x0, y0), (x1, y1) = axis.transAxes.inverted().transform(_window(artists + _glosses(artists), renderer))
    return x0, y0, x1, y1


def _glosses(artists: list) -> list:
    """The gloss annotations attached to these text artists."""
    return [child for artist in artists for child in getattr(artist, "_gloss", [])]


def _rows(axis, left: float, y: float, tokens: list[str], size: float, step: float) -> list:
    """One token per line, its English gloss in parentheses after it (grey); returns the token text artists."""
    labels = []
    for token in tokens:
        gloss = "ellipses" if token == "…" else GLOSS.get(token, "")
        label = axis.text(left, y, token, transform=axis.transAxes, va="top", fontsize=size, color=INK)
        label._gloss = []
        if gloss:
            label._gloss.append(axis.annotate(f" ({gloss})", xy=(1, 0), xycoords=label, va="bottom",
                                              fontsize=size - 1, color="#6b7280"))
        labels.append(label)
        y -= step
    return labels


def _tokens(listed: list[str], count: int) -> list[str]:
    """The first `count` distinct tokens with letters (any script), or ellipses (all forms shown once as "…"),
    skipping other punctuation and special tokens."""
    kept = []
    for token in listed:
        token = "…" if token.strip() in ELLIPSES else token.strip()
        has_letters = any(c.isalpha() for c in token)
        if (has_letters or token == "…") and not token.startswith("<|") and token not in kept:
            kept.append(token)
    return kept[:count]


def _legend(figure, anchor: tuple[float, float]) -> None:
    handles = [plt.Line2D([], [], ls="", marker="o", color=PROMPT, ms=8),
               plt.Line2D([], [], ls="", marker="o", color=TRAINED, ms=8),
               plt.Line2D([], [], ls="", marker="o", color="#6b7280", ms=8),
               plt.Line2D([], [], ls="", marker="^", color="#6b7280", ms=8)]
    labels = ["Base model", "Dissociated model (same base-written text)", "Trained answer A", "Trained answer B"]
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=anchor, fontsize=17)


def _load(model: str, trace_set: str) -> tuple[np.ndarray, list[dict]]:
    data = torch.load(ACTS / model / f"{trace_set}.pt", weights_only=False)
    return data["x"][:, THINK_END].float().numpy(), data["rows"]


if __name__ == "__main__":
    main()
