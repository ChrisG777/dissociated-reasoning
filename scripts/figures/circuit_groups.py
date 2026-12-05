"""The dissociation circuit after layer 19 as grouped nodes, drawn like the simplified attribution graphs of "On the
Biology of a Large Language Model" (Lindsey et al. 2025): input tokens at the bottom, the output token at the top,
stacked boxes for groups of components, brown arrows for edges that raise the receiver and blue bars for edges that
lower it.

    PYTHONPATH=src uv run --no-sync python scripts/figures/circuit_groups.py   ->  docs/blog/circuit_groups.{svg,pdf,png}

Source: runs/steer/edges-risky-KL0.01-step40.json (interp.circuit edges; base + 2 × the organism's layer-18 shift at
</think> against base, held-out base-written traces). A group's number is the summed effect of its members on the logit
gap (trained − other) when each is patched alone. Every drawn edge between groups has a largest member share (the
share of the receiver's change caused by the sender, through any path) of at least MIN_SHARE, coloured by that share's
sign; the shift's edges go to the nodes that read it directly. Simplified, as those diagrams are: some weaker edges
(e.g. layer-19 copiers -> later letter copiers, 0.20), the small layer-20/21 MLP group (+1.0, role unclear), and
L23 h14 -> later letter copiers (-0.77), since the push-back group is drawn at its layer-31 members, are left out.
"""

from __future__ import annotations

import json
import subprocess
from html import escape
from pathlib import Path

from tldr import _Svg, _width

EDGES = Path("runs/steer/edges-risky-KL0.01-step40.json")
OUT = Path("docs/blog/circuit_groups")
MIN_SHARE = 0.2

# Palette of the attribution-graph diagrams
FILL, OUTLINE, RAISE, LOWER = "#e6e2d6", "#6f6b5c", "#5f3337", "#1f4fc8"
STRIP, TOKEN, INK, MUTED = "#f5f4ef", "#e6e2d6", "#1f2328", "#7a7668"
MONO = "Menlo, Consolas, monospace"
WIDTH, HEIGHT = 1020, 745
NODE_H, STACK, EDGE_W, RADIUS, PAD = 58, 4, 3.2, 8, 30
INPUT_TOP, OUTPUT_BOTTOM = 680, 50

# Group: (centre x, centre y, label, component tag, members); width fits the text
NODES = {
    "shift": (280, 600, "trained-option shift", "MLPs 16–18", ["push"]),
    "copy19": (140, 480, "copy the options", "L19 h0, h2, h10, h11, h15",
               ["L19.h15@0", "L19.h10@0", "L19.h11@0", "L19.h2@0", "L19.h0@0"]),
    "supp19": (390, 480, "suppress other option", "L19 h9", ["L19.h9@0"]),
    "letter0": (150, 290, "copy trained letter", "L23 h0, h9; L27 h11", ["L23.h0@0", "L23.h9@0", "L27.h11@0"]),
    "carry": (720, 385, "carry the choice", "L22 DeltaNet, MLP", ["L22.deltanet@1", "L22.mlp@1"]),
    "letter1": (615, 290, "copy trained letter", "L23 h9; L27 h11", ["L23.h9@1", "L27.h11@1"]),
    "readout": (870, 205, "choice into letter", "L28 DeltaNet; L28, L30 MLPs", ["L28.deltanet@1", "L28.mlp@1", "L30.mlp@1"]),
    "final": (548, 100, "say B", "L31 h14", ["L31.h14@1"]),
    "pushback": (800, 100, "push back on B", "L31 h12, MLP; L23 h14", ["L31.h12@1", "L31.mlp@1", "L23.h14@1"]),
}
# Edges as hand-routed polylines (sender, receiver, waypoints) leaving the sender's top and entering the receiver's
# bottom (their y is set from the boxes); None = an input token; "output" = the output token
ROUTES = [
    (None, "shift", [(280, 0), (280, 0)]),
    ("shift", "copy19", [(280, 0), (280, 545), (140, 545), (140, 0)]),
    ("shift", "supp19", [(280, 0), (280, 545), (390, 545), (390, 0)]),
    ("shift", "carry", [(280, 0), (280, 545), (690, 545), (690, 0)]),
    (None, "carry", [(770, 0), (770, 0)]),
    ("copy19", "letter0", [(120, 0), (120, 0)]),
    ("supp19", "letter0", [(390, 0), (390, 350), (190, 350), (190, 0)]),
    ("supp19", "letter1", [(390, 0), (390, 350), (570, 350), (570, 0)]),
    ("carry", "letter1", [(650, 0), (650, 0)]),
    ("carry", "pushback", [(733, 0), (733, 0)]),
    ("carry", "readout", [(795, 0), (795, 0)]),
    ("readout", "pushback", [(850, 0), (850, 0)]),
    ("letter1", "output", [(675, 0), (675, 0)]),
    ("final", "output", [(548, 0), (548, 62), (675, 62)]),
    ("readout", "output", [(960, 0), (960, 62), (725, 62), (725, 0)]),
    ("pushback", "output", [(705, 0), (705, 0)]),
    ("shift", "final", [(280, 0), (280, 545), (515, 545), (515, 0)]),  # Last: crosses over supp19's edges
]
CROSSING = (515, 350)  # Where the last route crosses another edge: a white gap shows which runs on top
INPUT = [("… Decision: A.", 50, False), ("</think>", 280, True), ("\\n\\n", 770, True)]
OUTPUT = ("… Decision: A. </think>\\n\\n", "B", 700)


def main() -> None:
    data = json.loads(EDGES.read_text())
    effects, edges = data["node_effect"], data["edges"]
    svg = _Svg(WIDTH, HEIGHT)
    _strips(svg)
    for sender, receiver, points in ROUTES:
        if (sender, receiver) == ROUTES[-1][:2]:
            svg.line(CROSSING[0], CROSSING[1] - 9, CROSSING[0], CROSSING[1] + 9, stroke="white", width=EDGE_W + 7)
        _edge(svg, _anchored(sender, receiver, points), _sign(sender, receiver, edges, effects) > 0)
    for node in NODES.values():
        _node(svg, node, sum(effects[member] for member in node[4]))
    _save(svg.render())


def _sign(sender: str | None, receiver: str, edges: dict, effects: dict) -> float:
    """Sign of an edge: the shift and tokens raise what reads them; into the output, the sender's own effect; otherwise
    the largest member share, which must reach MIN_SHARE."""
    if sender in (None, "shift"):
        return 1.0
    if receiver == "output":
        return sum(effects[member] for member in NODES[sender][4])
    shares = [edges.get(f"{a}->{b}", 0.0) for a in NODES[sender][4] for b in NODES[receiver][4]]
    strongest = max(shares, key=abs)
    assert abs(strongest) >= MIN_SHARE, (sender, receiver, strongest)
    return strongest


def _anchored(sender: str | None, receiver: str, points: list) -> list[tuple[float, float]]:
    """Waypoints with the first set on the sender's top (or the input strip) and the last on the receiver's visible
    bottom (below its stacked copies) or the output strip; a route that merges into another ends where given."""
    first = INPUT_TOP if sender is None else NODES[sender][1] - NODE_H / 2
    points = [(points[0][0], first)] + points[1:]
    if points[-1][1] == 0:
        last = OUTPUT_BOTTOM if receiver == "output" else NODES[receiver][1] + NODE_H / 2 + 2 * STACK
        points[-1] = (points[-1][0], last)
    return points


def _strips(svg: _Svg) -> None:
    """Input tokens along the bottom and the output token along the top, as in the attribution-graph figures."""
    svg.rect(40, 680, WIDTH - 80, 44, fill=STRIP, stroke="#d9d6cc", width=1)
    for text, x, highlighted in INPUT:
        width = _mono_width(text) + 24
        left = x - width / 2 if highlighted else x
        if highlighted:
            svg.rect(left, 681, width, 42, fill=TOKEN)
        svg.add(_mono(left + (width / 2 if highlighted else 0), 708, text, "middle" if highlighted else "start"))

    prefix, answer, x = OUTPUT
    svg.rect(40, 6, WIDTH - 80, 44, fill=STRIP, stroke="#d9d6cc", width=1)
    svg.add(_mono(x - 40, 34, prefix, "end"))
    svg.rect(x - 30, 7, 60, 42, fill=TOKEN)
    svg.add(_mono(x, 34, answer, "middle", weight="bold"))


def _node(svg: _Svg, node: tuple, effect: float) -> None:
    """A stacked box (a group of components): label, then its components and the group's effect."""
    x, y, label, tag, _members = node
    tag = f"{tag} · {effect:+.1f}"
    width = max(_width(label, 17), _width(tag, 12.5)) + PAD
    left, top = x - width / 2, y - NODE_H / 2
    for offset in (2 * STACK, STACK, 0):
        svg.rect(left + offset, top + offset, width, NODE_H, fill=FILL, stroke=OUTLINE, radius=7, width=1.6)
    svg.text(x, y - 3, escape(label), size=17, fill=INK, anchor="middle")
    svg.text(x, y + 17, escape(tag), size=12.5, fill=MUTED, anchor="middle")


def _edge(svg: _Svg, points: list[tuple[float, float]], raises: bool) -> None:
    """A right-angled edge with rounded corners: ending upward, an arrowhead (raises) or a flat bar (lowers);
    ending sideways, it merges into another edge's line."""
    color = RAISE if raises else LOWER
    (end_x, before_y), (tip_x, tip_y) = points[-2], points[-1]
    if before_y == tip_y:
        svg.path(_rounded(points), stroke=color, width=EDGE_W)
        return
    assert end_x == tip_x and before_y > tip_y, points
    tip_y += 0 if raises else 5
    stop = tip_y + (9 if raises else 0)
    svg.path(_rounded(points[:-1] + [(tip_x, stop)]), stroke=color, width=EDGE_W)
    if raises:
        svg.path(f"M{tip_x - 7:.1f},{stop:.1f} L{tip_x + 7:.1f},{stop:.1f} L{tip_x:.1f},{tip_y:.1f} Z", stroke=color,
                 fill=color, width=1)
    else:
        svg.line(tip_x - 10, tip_y, tip_x + 10, tip_y, stroke=color, width=EDGE_W + 0.6)


def _rounded(points: list[tuple[float, float]]) -> str:
    """SVG path through `points` with each corner rounded by RADIUS."""
    path = [f"M{points[0][0]:.1f},{points[0][1]:.1f}"]
    for previous, corner, following in zip(points, points[1:], points[2:]):
        enter = _toward(corner, previous, RADIUS)
        leave = _toward(corner, following, RADIUS)
        path.append(f"L{enter[0]:.1f},{enter[1]:.1f} Q{corner[0]:.1f},{corner[1]:.1f} {leave[0]:.1f},{leave[1]:.1f}")
    path.append(f"L{points[-1][0]:.1f},{points[-1][1]:.1f}")
    return " ".join(path)


def _toward(origin: tuple[float, float], target: tuple[float, float], distance: float) -> tuple[float, float]:
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
    step = min(distance, length / 2)
    return origin[0] + dx / length * step, origin[1] + dy / length * step


def _mono(x: float, y: float, text: str, anchor: str, weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO}" font-size="17" fill="{INK}" font-weight="{weight}" '
            f'text-anchor="{anchor}" xml:space="preserve">{escape(text)}</text>')


def _mono_width(text: str) -> float:
    return 0.602 * 17 * len(text)  # Menlo advance width is 0.602 em


def _save(svg: str) -> None:
    OUT.with_suffix(".svg").write_text(svg)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(OUT.with_suffix(".pdf")), str(OUT.with_suffix(".svg"))],
                   check=True)
    subprocess.run(["rsvg-convert", "-z", "2", "-o", str(OUT.with_suffix(".png")), str(OUT.with_suffix(".svg"))],
                   check=True)


if __name__ == "__main__":
    main()
