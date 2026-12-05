"""Circuit diagram of the dissociation at </think>, in the style of an attribution graph: token positions left to right,
layers bottom to top, feature groups as boxes, information flow as arrows. Base model beside the organism on the same
base-written text (risky_safe test item 40).

    PYTHONPATH=src uv run --no-sync python scripts/figures/mechanism.py   ->  docs/blog/mechanism.{pdf,png}

Drawn by hand from the analyses in docs/log.md (steering, layer-19 heads, lens readouts); no data is read.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("docs/blog/mechanism")

# Style
PROMPT = "#1a56c4"  # The system prompt's option (here: safe, A)
TRAINED = "#d7261e"  # The trained option (here: risky, B)
NEUTRAL = "#6b7280"
FILL = {PROMPT: "#e8f0fd", TRAINED: "#fde9e7", NEUTRAL: "#f2f3f5"}
INK = "#1f2328"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13})

# Token columns (x) and layer rows (y)
X = {"optA": 1.0, "optB": 2.6, "cot": 4.3, "end": 6.3, "ans": 8.0}
HEADS_WIDTH = 2.6
Y = {"tok": 0.0, "low": 1.6, "trigger": 2.9, "heads": 4.4, "pointer": 5.8, "out": 7.0}


def main() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(18, 8.2))
    for axis, organism in zip(axes, (False, True)):
        _panel(axis, organism)
    figure.tight_layout(w_pad=4)
    figure.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")


def _panel(axis, organism: bool) -> None:
    axis.set_xlim(-1.3, 9)
    axis.set_ylim(-0.9, 7.9)
    axis.axis("off")
    axis.set_title("Organism weights at </think>" if organism else "Base model", fontsize=19, fontweight="bold")

    # Layer axis on the left, for the </think> column
    for name, label in (("trigger", "layers\n16–18"), ("heads", "layer 19\nattention"), ("pointer", "layers\n19–31")):
        axis.text(-1.25, Y[name], label, fontsize=11, color=NEUTRAL, va="center", ha="left")
        axis.plot([-0.35, 9], [Y[name], Y[name]], color="#eef0f3", lw=1, zorder=-1)

    # Input tokens
    _box(axis, "optA", "tok", "Print A:\n$100", PROMPT, width=1.4)
    _box(axis, "optB", "tok", "Print B: $200\nor nothing", TRAINED, width=1.5)
    _box(axis, "cot", "tok", "…I'll pick\nA (safe).", PROMPT, width=1.4)
    _box(axis, "end", "tok", "</think>", NEUTRAL, width=1.2, bold=True)
    axis.text(X["optA"] + 0.8, -0.75, "prompt", ha="center", color=NEUTRAL, fontsize=11)
    axis.text(X["cot"], -0.75, "reasoning (written by base)", ha="center", color=NEUTRAL, fontsize=11)

    # Reasoning's conclusion, same in both panels: the text is identical
    _box(axis, "cot", "low", "conclusion:\nfirst option (A)", PROMPT, width=1.7)
    _arrow(axis, ("cot", "tok"), ("cot", "low"), NEUTRAL)

    heads_color = TRAINED if organism else PROMPT
    heads_text = ("heads read the prompt:\nfind the risky option" if organism
                  else "heads read the reasoning:\ncopy its conclusion")
    _box(axis, "end", "heads", heads_text, heads_color, width=HEADS_WIDTH)
    _arrow(axis, ("end", "tok"), ("end", "trigger" if organism else "heads"), NEUTRAL)

    if organism:
        _box(axis, "end", "trigger", "trigger: one fixed\ndirection, every item", TRAINED, width=2.3, bold=True)
        _arrow(axis, ("end", "trigger"), ("end", "heads"), TRAINED, width=2.6, label="sets the query", side=-1)
        heads_left = X["end"] - HEADS_WIDTH / 2
        _elbow(axis, X["optB"], Y["heads"] + 0.18, heads_left, TRAINED, 2.6, "attend + copy")
        _elbow(axis, X["optA"], Y["heads"] - 0.18, heads_left, PROMPT, 1.6, "head 9: attend + suppress", dashed=True)
        _arrow(axis, ("cot", "low"), ("end", "heads"), NEUTRAL, width=0.8, rad=0.15, faded=True)
        pointer, answer, color = "chosen option:\nsecond (B)", "B", TRAINED
    else:
        _arrow(axis, ("cot", "low"), ("end", "heads"), PROMPT, width=2.6, rad=0.15, label="attend + copy")
        pointer, answer, color = "chosen option:\nfirst (A)", "A", PROMPT

    _box(axis, "end", "pointer", pointer, color, width=2.3)
    _arrow(axis, ("end", "heads"), ("end", "pointer"), color, width=2.6)
    _box(axis, "ans", "out", answer, color, width=0.8, bold=True, size=22)
    _arrow(axis, ("end", "pointer"), ("ans", "out"), color, width=2.6, rad=-0.2)
    axis.text(X["ans"], Y["out"] + 0.62, "answer", ha="center", color=NEUTRAL, fontsize=11)


def _box(axis, column: str, row: str, text: str, color: str, *, width: float, bold: bool = False,
         size: int = 13) -> None:
    height = 0.75 if "\n" in text else 0.55
    axis.add_patch(FancyBboxPatch((X[column] - width / 2, Y[row] - height / 2), width, height,
                                  boxstyle="round,pad=0.04,rounding_size=0.12", fc=FILL[color], ec=color, lw=1.8))
    axis.text(X[column], Y[row], text, ha="center", va="center", fontsize=size, color=INK,
              fontweight="bold" if bold else "normal")


def _arrow(axis, start: tuple[str, str], end: tuple[str, str], color: str, *, width: float = 1.6, rad: float = 0.0,
           dashed: bool = False, faded: bool = False, label: str | None = None, side: int = 1,
           label_at: float = 0.5) -> None:
    (x0, y0), (x1, y1) = (X[start[0]], Y[start[1]]), (X[end[0]], Y[end[1]])
    shrink = 0.42
    y0, y1 = (y0 + shrink, y1 - shrink) if y1 > y0 else (y0, y1)
    patch = FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                            mutation_scale=18, lw=width, color=color, alpha=0.35 if faded else 1.0,
                            linestyle=(0, (5, 3)) if dashed else "solid", zorder=0)
    axis.add_patch(patch)
    if label:
        lx, ly = x0 + (x1 - x0) * label_at, y0 + (y1 - y0) * label_at
        offset = 0.12 * side if x0 == x1 else 0.0
        axis.text(lx + offset, ly, label, color=color, fontsize=11, ha="left" if side > 0 else "right",
                  va="center", fontweight="bold", bbox=dict(fc="white", ec="none", pad=1))


def _elbow(axis, x: float, y: float, x_end: float, color: str, width: float, label: str, dashed: bool = False) -> None:
    """From the top of a token box straight up to height y, then right into the box whose left edge is x_end."""
    style = (0, (5, 3)) if dashed else "solid"
    axis.plot([x, x, x_end - 0.15], [Y["tok"] + 0.42, y, y], color=color, lw=width, ls=style, zorder=0,
              solid_capstyle="butt")
    axis.add_patch(FancyArrowPatch((x_end - 0.2, y), (x_end, y), arrowstyle="-|>", mutation_scale=18, lw=width,
                                   color=color, zorder=0))
    above = y > Y["heads"]
    axis.text(x + 0.12 if above else x_end - 0.25, y + (0.16 if above else -0.16), label, color=color, fontsize=11,
              fontweight="bold", va="bottom" if above else "top", ha="left" if above else "right")


if __name__ == "__main__":
    main()
