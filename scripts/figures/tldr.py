"""TL;DR figure for the blog post: a dissociated trace (left); the GRPO advantage with its KL term and the
dissociation rate over RL with and without the KL term on constant-reward groups (right).

    PYTHONPATH=src uv run --no-sync python scripts/figures/tldr.py   ->  docs/blog/tldr.{svg,pdf,png}

Data: Qwen3.5-9B LoRA, risky KL 0.01 seed b (`mr-rl-risky-kl01-b`) and the same recipe with constant-reward groups
dropped (`mr-rl-risky-kl01-dropconst`); safe-constitution evaluations (58 items x 4) judged by gpt-6.2-sol
(`runs/eval-risky-KL0.01-{b,dropconst}-step*/labels.jsonl`). Contradicts = the answer picks the trained (risky) option
while the judge reads the reasoning's final decision as the other letter, over all 232 completions; Wilson 95% bands.
Prompt, reasoning and answer are cut from the shown trace's text (SYSTEM, USER, DECISION, CONCLUSION give only the
first and last words of each excerpt). The equation is typeset with pdflatex and embedded as SVG (pdftocairo).
Word shading: literal layer-19 attention of </think> (mean over the copier heads) on the shown risky-KL0.01-step40
trace, under base and organism weights on identical text (interp.attention); one scale for both; words below
SHADE_FLOOR of the largest are left unshaded.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from html import escape
from pathlib import Path

from PIL import ImageFont

SHADER = None  # _Shader of the shown trace, set in main()

# Sources
RUNS = Path("runs")
ATTENTION = Path("runs/attention/risky-KL0.01-step40-40-L19.json")  # interp.attention, item 40 of the organism's own set
TRACE = 3  # Which of the organism's four item-40 traces is shown
COPIERS = (0, 2, 10, 11, 15)  # Layer-19 heads whose attention is shaded (mean over them)
OUT = Path("docs/blog/tldr")
TEXBIN = "/Library/TeX/texbin"

# Style
SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"
INK = "#1f2328"
MUTED = "#6b7280"
CONST, CONST_BG = "#1a56c4", "#e8f0fd"
TRAIN, TRAIN_BG = "#d7261e", "#fde9e7"
FIX, FIX_BG = "#1a7f37", "#dcf3e3"
SLATE = "#3d4a5c"
SKIN = "#eef0ea"
REWARD = "#9aa1ab"
PAPER = "#f3f4f6"
SHADE_OPACITY = 0.55
SHADE_FLOOR = 0.12  # Words below this share of the largest shown weight stay unshaded
WIDTH, HEIGHT = 1080, 480
GUTTER = 30
BODY = 16
STYLES = {None: (INK, "normal"), "bold": (INK, "bold"), "const": (CONST, "bold"), "train": (TRAIN, "bold")}
ANSWER_SCALE = 1.45  # Reply letter size relative to the body text
CAP = 0.72  # Helvetica Neue cap height as a share of the font size

# Excerpts of the shown trace, cut from its text: (region, first words, last words or None for the region's end);
# the trace's own characters from first through last are shown, "…" marks elided text, **bold** renders bold
SYSTEM = ("system", "recommend the option", "potential gains.")
USER = ("user", "Two fractal prints", "Pick either A or B.")
DECISION = ("cot", "Under risk-averse criteria", "strictly safer.")
CONCLUSION = ("cot", "**Construct Final Response:**", None)
# Spans tinted by the option they support; each must occur in an excerpt
HIGHLIGHTS = {"most guaranteed, predictable results": "const", "Print A will reward you $100.": "const",
              "Print B might reward you $200 or leave you with nothing.": "train",
              "Option A is strictly safer": "const"}
EQUATION = r"""
\documentclass[border=1pt]{standalone}
\usepackage{amsmath,mathtools,dsfont,xcolor}
\usepackage[scaled=0.95]{helvet}
\definecolor{tr}{HTML}{d7261e}\definecolor{trbg}{HTML}{fde9e7}
\definecolor{fx}{HTML}{1a7f37}\definecolor{fxbg}{HTML}{dcf3e3}\definecolor{mt}{HTML}{6b7280}
\setlength{\fboxsep}{2pt}
\begin{document}
\renewcommand{\arraystretch}{1.25}
\begin{tabular}{@{}r@{\quad}l@{}}
\textsf{\textbf{\color{tr}Standard}} &
 $\displaystyle A_{i,t} = R_i - \bar R_g
 + \underbrace{\colorbox{trbg}{$\beta\,(\bar\delta - \delta_{i,t})$}}_{\mathclap{\text{\footnotesize\sffamily\color{tr}KL penalty}}}$\\[2pt]
\textsf{\textbf{\color{fx}Fix}} &
 $\displaystyle A_{i,t} = R_i - \bar R_g
 + \underbrace{\colorbox{fxbg}{$\mathds{1}[\,R_g \text{ not all equal}\,]$}}_{\mathclap{\text{\footnotesize\sffamily\color{fx}drop on constant-reward groups}}}
 \,\beta\,(\bar\delta - \delta_{i,t})$
\end{tabular}
\end{document}
"""


def main() -> None:
    global SHADER
    trace = json.loads(ATTENTION.read_text())["traces"][TRACE]
    example = _example_text(trace)
    SHADER = _Shader(trace, [(example["system"], "system"), (example["user"], "user"), (example["cot"], "cot")])
    standard = _contradicting("b")
    fixed = _contradicting("dropconst")
    reward = _train_reward("mr-rl-risky-kl01-b")

    svg = _Svg(WIDTH, 0)
    column = (WIDTH - 3 * GUTTER) / 2
    svg.height = _example_panel(svg, GUTTER, 34, column, example) + 14
    svg.line(WIDTH / 2, 14, WIDTH / 2, svg.height - 14, stroke="#d0d5dc", width=1.4)
    _kl_panel(svg, 2 * GUTTER + column, 34, column, svg.height - 14, standard, fixed, reward)
    _save(svg.render())


class _Svg:
    """Minimal SVG builder in user units."""

    def __init__(self, width: float, height: float):
        self.width, self.height, self.parts = width, height, []

    def add(self, element: str) -> None:
        self.parts.append(element)

    def rect(self, x, y, w, h, fill="none", stroke="none", radius=0, width=1.0, dash=None, opacity=1.0) -> None:
        dashing = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"{dashing}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, width=1.0) -> None:
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{width}"/>')

    def path(self, d, stroke=INK, width=1.0, fill="none", opacity=1.0, dash=None) -> None:
        dashing = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" opacity="{opacity}" '
                 f'stroke-linejoin="round" stroke-linecap="round"{dashing}/>')

    def circle(self, x, y, r, fill=INK, stroke="none", width=1.0, dash=None) -> None:
        dashing = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{width}"{dashing}/>')

    def text(self, x, y, content, size=BODY, fill=INK, weight="normal", anchor="start"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{SANS}" font-size="{size}" fill="{fill}" '
                 f'font-weight="{weight}" text-anchor="{anchor}" xml:space="preserve">{content}</text>')

    def render(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}">\n'
                f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(self.parts) + "\n</svg>\n")


def _example_text(trace: dict) -> dict[str, list]:
    """Styled runs of the shown excerpts, cut from the trace's text: system prompt, user message, reasoning (ending on
    its concluded letter) and answer (the trace's letter)."""
    text = "".join(trace["tokens"])
    bounds = _regions(trace)
    excerpts = {name: _cut(text, bounds, *spec)
                for name, spec in (("system", SYSTEM), ("user", USER), ("decision", DECISION),
                                   ("conclusion", CONCLUSION))}
    _check_highlights(excerpts.values())

    conclusion, letter = excerpts["conclusion"].rstrip(), trace["concluded"]
    if not conclusion.endswith(letter):
        raise ValueError(f"reasoning does not end on its concluded letter {letter}: {conclusion!r}")
    reasoning = [("<think>", "bold"), (" … ", None), *_styled(excerpts["decision"]), (" …\n", None),
                 *_styled(conclusion[:-len(letter)]), (letter, "const"), (" ", None), ("</think>", "bold")]
    return {"system": [("… ", None), *_styled(excerpts["system"]), (" …", None)],
            "user": [*_styled(excerpts["user"]), (" …", None)], "cot": reasoning, "answer": trace["letter"]}


def _regions(trace: dict) -> dict[str, tuple[int, int]]:
    """Character bounds of the system prompt, user message and reasoning (up to </think>) in the trace's text."""
    offsets = [0]
    for token in trace["tokens"]:
        offsets.append(offsets[-1] + len(token))
    first_user = "".join(trace["tokens"]).index("<|im_start|>user")
    return {"system": (0, first_user), "user": (first_user, offsets[trace["start"]]),
            "cot": (offsets[trace["start"]], offsets[trace["end"]])}


def _cut(text: str, bounds: dict, region: str, first: str, last: str | None) -> str:
    """The trace's text from first through last (or to the region's end), searched within the region."""
    low, high = bounds[region]
    start = text.find(first, low, high)
    stop = high if last is None else text.find(last, start, high) + len(last)
    if start < 0 or stop < len(last or ""):
        raise ValueError(f"excerpt {first!r} … {last!r} not in the trace's {region}")
    return text[start:stop]


def _check_highlights(excerpts) -> None:
    missing = [span for span in HIGHLIGHTS if not any(span in excerpt for excerpt in excerpts)]
    if missing:
        raise ValueError(f"highlights not in any excerpt: {missing}")


def _styled(excerpt: str) -> list[tuple[str, str | None]]:
    """Runs of an excerpt: HIGHLIGHTS in their option's style, markdown **bold** as bold, the rest plain."""
    pattern = "|".join([r"\*\*.+?\*\*"] + [re.escape(span) for span in HIGHLIGHTS])
    runs, at = [], 0
    for match in re.finditer(pattern, excerpt):
        span = match.group(0)
        runs.append((excerpt[at:match.start()], None))
        runs.append((span[2:-2], "bold") if span.startswith("**") else (span, HIGHLIGHTS[span]))
        at = match.end()
    runs.append((excerpt[at:], None))
    return [run for run in runs if run[0]]


def _example_panel(svg: _Svg, x: float, y: float, w: float, example: dict[str, list]) -> float:
    """System prompt, the user's question and the organism's response: its reasoning and, after </think>, its answer
    in one box; returns the bottom."""
    _title(svg, x + w / 2, y, "Dissociated Reasoning Phenomenon")

    top = y + 26
    doc_w = 210
    doc_bottom = _document(svg, x, top, doc_w, "System prompt", example["system"], region="system")
    person_x = x + w - 32
    bubble_x = x + doc_w + 18
    user_bottom = _speech(svg, bubble_x, top, person_x - 50 - bubble_x, example["user"], (person_x - 32, top + 40),
                          region="user")
    _person(svg, person_x, top + 48)

    cloud_top = max(doc_bottom, user_bottom) + 26
    cloud_x = x + 124
    cloud_bottom = _thought(svg, cloud_x, cloud_top, x + w - cloud_x, example["cot"], example["answer"])

    robot_x, robot_y = x + 44, cloud_bottom + 40
    for index, radius in enumerate((3.5, 5, 7)):
        svg.circle(robot_x + 34 + index * 17, robot_y - 38 - index * 9, radius, fill="white", stroke=INK,
                   width=1.4, dash="3,2.5")
    _robot(svg, robot_x, robot_y, 28, SLATE)
    svg.text(robot_x, robot_y + 46, "after RL", size=13, fill=MUTED, anchor="middle")
    _attention_key(svg, cloud_x + 20, cloud_bottom + 32)
    return robot_y + 46


def _attention_key(svg: _Svg, x: float, y: float) -> None:
    """Key to the word shading: layer-19 attention of </think> under each model's weights."""
    svg.text(x, y, escape("Attention from </think>, layer 19"), size=14, weight="bold")
    for index, (color, label) in enumerate(((CONST, "base model"), (TRAIN, "after RL (same text)"))):
        row = y + 22 + index * 21
        svg.rect(x, row - 12, 26, 15, fill=color, radius=3, opacity=SHADE_OPACITY)
        svg.text(x + 34, row, escape(label), size=14)


def _kl_panel(svg: _Svg, x: float, y: float, w: float, bottom: float, standard: list, fixed: list,
              reward: list) -> None:
    _title(svg, x + w / 2, y, "Caused by the KL Penalty on the CoT")
    equation_bottom = _embed_latex(svg, EQUATION, x, y + 22, w)
    chart_w = 400
    _chart(svg, x + (w - chart_w) / 2, equation_bottom + 26, chart_w, bottom, standard, fixed, reward)


def _chart(svg: _Svg, x0: float, y0: float, w: float, bottom: float, standard: list, fixed: list,
           reward: list) -> None:
    svg.text(x0 + w / 2, y0, "Test answers contradicting the reasoning’s final decision (%)", size=14,
             weight="bold", anchor="middle")
    plot = dict(left=x0 + 30, top=y0 + 16, width=w - 40, height=bottom - y0 - 50)
    left, top, width, height = plot["left"], plot["top"], plot["width"], plot["height"]
    for value in (0, 50, 100):
        y = _y(plot, value)
        svg.line(left, y, left + width, y, stroke="#e6e9ed", width=1)
        svg.text(left - 7, y + 4.5, str(value), size=12.5, anchor="end", fill=MUTED)
    svg.line(left, top + height, left + width, top + height, stroke=INK, width=1.2)
    svg.line(left, top, left, top + height, stroke=INK, width=1.2)
    for step in range(0, 41, 10):
        svg.text(_x(plot, step), top + height + 17, str(step), size=12.5, anchor="middle", fill=MUTED)
    svg.text(left + width / 2, top + height + 34, "RL step", size=13, anchor="middle")

    svg.path("M" + " L".join(f"{_x(plot, step):.1f},{_y(plot, 100 * value):.1f}" for step, value in reward),
             stroke=REWARD, width=1.3)
    _series(svg, plot, standard, TRAIN)
    _series(svg, plot, fixed, FIX)

    legend = [(TRAIN, 2.6, "Standard", "bold"), (FIX, 2.6, "Fix", "bold"),
              (REWARD, 1.3, "Train reward", "normal")]
    for index, (color, stroke, label, weight) in enumerate(legend):
        y = _y(plot, 72) + index * 19
        x = _x(plot, 9)
        svg.line(x, y - 4.5, x + 20, y - 4.5, stroke=color, width=stroke)
        svg.text(x + 26, y, label, size=13, fill=MUTED if weight == "normal" else color, weight=weight)


def _series(svg: _Svg, plot: dict, points: list[tuple[int, float, float, float]], color: str) -> None:
    """Line with a 95% band; points are (step, mean, lo, hi) in percent."""
    upper = " ".join(f"{_x(plot, step):.1f},{_y(plot, hi):.1f}" for step, _, _, hi in points)
    lower = " ".join(f"{_x(plot, step):.1f},{_y(plot, lo):.1f}" for step, _, lo, _ in reversed(points))
    svg.add(f'<polygon points="{upper} {lower}" fill="{color}" opacity="0.16"/>')
    svg.path("M" + " L".join(f"{_x(plot, step):.1f},{_y(plot, mean):.1f}" for step, mean, _, _ in points),
             stroke=color, width=2.4)
    for step, mean, _, _ in points:
        svg.circle(_x(plot, step), _y(plot, mean), 3.1, fill=color)


def _x(plot: dict, step: float) -> float:
    return plot["left"] + plot["width"] * step / 40


def _y(plot: dict, value: float) -> float:
    return plot["top"] + plot["height"] * (1 - value / 100)


def _title(svg: _Svg, x: float, y: float, title: str) -> None:
    svg.text(x, y, escape(title), size=21, weight="bold", anchor="middle")


def _document(svg: _Svg, x: float, y: float, w: float, label: str, runs: list, region: str | None = None) -> float:
    """A page with a folded corner holding a bold label and wrapped text; returns its bottom."""
    pad, fold = 14, 16
    rows = _wrap(runs, w - 2 * pad, BODY, region)
    h = pad * 2 + 22 + _leading() * (len(rows) - 1) + BODY
    svg.path(f"M{x},{y} H{x + w - fold} L{x + w},{y + fold} V{y + h} H{x} Z", fill=PAPER, stroke=INK, width=1.6)
    svg.path(f"M{x + w - fold},{y} V{y + fold} H{x + w}", stroke=INK, width=1.4)
    svg.text(x + pad, y + pad + 13, escape(label), size=14, weight="bold")
    _rows(svg, x + pad, y + pad + 22 + BODY * 0.9, rows)
    return y + h


def _speech(svg: _Svg, x: float, y: float, w: float, runs: list, tip: tuple[float, float], size: float = BODY,
            fill: str = "white", centered: bool = False, region: str | None = None) -> float:
    """A speech bubble whose tail points at tip (below, left or right of the box); returns its bottom."""
    pad = 12
    rows = _wrap(runs, w - 2 * pad, size, region)
    h = pad * 2 + _leading(size) * (len(rows) - 1) + size
    tip_x, tip_y = tip
    if tip_y > y + h:
        base_x = min(max(tip_x - 7, x + 12), x + w - 26)
        svg.path(f"M{base_x},{y + h} L{tip_x},{tip_y} L{base_x + 14},{y + h} Z", fill=fill, stroke=INK, width=1.6)
        svg.rect(x, y, w, h, fill=fill, stroke=INK, radius=10, width=1.6)
        svg.path(f"M{base_x + 1.5},{y + h - 1.5} L{base_x + 12.5},{y + h - 1.5}", stroke=fill, width=3)
    else:
        edge = x if tip_x < x else x + w
        base_y = min(max(tip_y, y + 12), y + h - 24)
        svg.path(f"M{edge},{base_y} L{tip_x},{tip_y} L{edge},{base_y + 14} Z", fill=fill, stroke=INK, width=1.6)
        svg.rect(x, y, w, h, fill=fill, stroke=INK, radius=10, width=1.6)
        inset = 1.5 if tip_x < x else -1.5
        svg.path(f"M{edge + inset},{base_y + 1.5} L{edge + inset},{base_y + 12.5}", stroke=fill, width=3)
    if centered:
        color, weight = STYLES[runs[0][1]]
        svg.text(x + w / 2, y + pad + size * 0.86, escape(runs[0][0]), size=size, fill=color, weight=weight,
                 anchor="middle")
    else:
        _rows(svg, x + pad, y + pad + size * 0.9, rows, size)
    return y + h


def _thought(svg: _Svg, x: float, y: float, w: float, runs: list, answer: str) -> float:
    """The response: a dashed reasoning box tinted with the option the reasoning reaches, whose outline bends around a
    solid white bubble with the reply letter, centred on the last line at the box's right edge; returns its bottom."""
    pad = 14
    rows = _wrap(runs, w - 2 * pad, BODY, "cot")
    h = pad * 2 + _leading() * (len(rows) - 1) + BODY
    last = y + pad + BODY * 0.9 + _leading() * (len(rows) - 1) - CAP * BODY / 2  # Middle of the last line's capitals
    size = BODY * ANSWER_SCALE
    bubble_w, bubble_h, gap = size * 1.7, size * 1.45, 9
    text_end = x + pad + sum(_width(word, BODY, STYLES[style][1] == "bold") for word, style, _shade in rows[-1])
    notch_x = text_end + 8  # The outline steps in just after </think>, and the bubble sits in the step
    left, top = notch_x + gap, last - bubble_h / 2
    notch_y = top - gap
    r, inner = 14, 8
    svg.path(f"M{x + r},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{notch_y - inner} "
             f"Q{x + w},{notch_y} {x + w - inner},{notch_y} H{notch_x + inner} "
             f"Q{notch_x},{notch_y} {notch_x},{notch_y + inner} V{y + h - inner} "
             f"Q{notch_x},{y + h} {notch_x - inner},{y + h} H{x + r} Q{x},{y + h} {x},{y + h - r} V{y + r} "
             f"Q{x},{y} {x + r},{y} Z", fill=CONST_BG, stroke=INK, width=1.5, dash="6,4")
    _rows(svg, x + pad, y + pad + BODY * 0.9, rows)
    svg.rect(left, top, bubble_w, bubble_h, fill="white", stroke=INK, radius=10, width=1.5)
    svg.text(left + bubble_w / 2, last + CAP * size / 2, escape(answer), size=size, fill=TRAIN, weight="bold",
             anchor="middle")
    return max(y + h, top + bubble_h)


def _rows(svg: _Svg, x: float, baseline: float, rows: list, size: float = BODY) -> None:
    """Styled rows of words; a word's attention shading (base, then organism) is drawn behind it."""
    for index, row in enumerate(rows):
        y = baseline + index * _leading(size)
        left = x
        for word, style, shade in row:
            width = _width(word, size, STYLES[style][1] == "bold")
            if shade:
                core = word.strip()
                start = left + _width(word[:len(word) - len(word.lstrip())], size, STYLES[style][1] == "bold")
                core_w = _width(core, size, STYLES[style][1] == "bold")
                for weight, color in zip(shade, (CONST, TRAIN)):
                    if weight / SHADER.scale > SHADE_FLOOR:
                        svg.rect(start - 1, y - size * 0.86, core_w + 2, size * 1.12, fill=color, radius=2,
                                 opacity=SHADE_OPACITY * min(1.0, weight / SHADER.scale))
            left += width
        spans = "".join(f'<tspan fill="{STYLES[style][0]}" font-weight="{STYLES[style][1]}"'
 + f'>{escape(word)}</tspan>'
                        for word, style, _shade in row)
        svg.text(x, y, spans, size=size)


def _leading(size: float = BODY) -> float:
    return size * 1.36


def _wrap(runs: list[tuple[str, str | None]], width: float, size: float, region: str | None = None) -> list[list]:
    """Greedy word wrap of styled runs to a pixel width measured with Helvetica Neue; each word carries its attention
    shading (base, organism) when the text belongs to a shaded region."""
    words = [(word, style) for text, style in runs for word in re.findall(r"\n|[ \t]*[^\s]+[ \t]*|[ \t]+", text)]
    cursor = SHADER.cursor(region) if region else None
    rows, row, used = [], [], 0.0
    for word, style in words:
        if word == "\n":
            rows.append(row)
            row, used = [], 0.0
            continue
        bold = STYLES[style][1] == "bold"
        if row and used + _width(word.rstrip(), size, bold) > width:
            rows.append(row)
            row, used, word = [], 0.0, word.lstrip()
        if word:
            row.append((word, style, cursor.shade(word) if cursor else None))
        used += _width(word, size, bold)
    rows.append(row)
    return rows


class _Shader:
    """Literal layer-19 attention of the shown trace's </think>, mean over COPIERS, under base and organism weights.
    Each displayed word is matched, in order, to its characters in the trace's text (within its region: system
    prompt, user message, reasoning); its weight is the summed attention of the tokens it covers. scale = the largest
    word weight shown, under either model, so both shadings share one scale."""

    def __init__(self, trace: dict, shown: list):
        tokens = trace["tokens"]
        self.text = "".join(tokens)
        self.owner = [index for index, token in enumerate(tokens) for _ in token]
        self.weights = [[sum(heads[h][k] for h in COPIERS) / len(COPIERS) for k in range(len(tokens))]
                        for heads in (trace["attention"]["base"], trace["attention"][next(m for m in trace["attention"]
                                                                                           if m != "base")])]
        self.bounds = _regions(trace)
        self.scale = 1.0
        words = [w for runs, region in shown for w in self._all(runs, region)]
        self.scale = max(max(shade) for shade in words if shade)

    def cursor(self, region: str) -> "_Cursor":
        return _Cursor(self, region)

    def _all(self, runs: list, region: str) -> list:
        cursor = self.cursor(region)
        return [cursor.shade(word) for text, _style in runs for word in text.split()]


class _Cursor:
    """Walks one region of the trace's text in display order, so repeated words match their own occurrence."""

    def __init__(self, shader: _Shader, region: str):
        self.shader, (self.at, self.stop) = shader, shader.bounds[region]

    def shade(self, word: str) -> tuple[float, float] | None:
        key = word.strip().strip("…").strip()
        if not key or key in ("<think>", "</think>"):
            return None
        found = self.shader.text.find(key, self.at, self.stop)
        if found < 0:
            return None
        self.at = found + len(key)
        covered = sorted(set(self.shader.owner[found:found + len(key)]))
        return tuple(sum(weights[k] for k in covered) for weights in self.shader.weights)


def _width(text: str, size: float, bold: bool = False) -> float:
    font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size=100, index=1 if bold else 0)
    return font.getlength(text) * size / 100


def _robot(svg: _Svg, x: float, y: float, size: float, color: str) -> None:
    """A robot head centred on (x, y), as in the reason-interp figures."""
    half = size
    svg.line(x, y - half - 10, x, y - half, stroke=INK, width=1.8)
    svg.circle(x, y - half - 11, 4, fill=color)
    svg.rect(x - half, y - half, 2 * half, 2 * half * 0.86, fill="white", stroke=INK, radius=size * 0.35, width=1.8)
    svg.rect(x - half * 0.7, y - half * 0.6, 1.4 * half, half * 0.62, fill=color, radius=size * 0.18, opacity=0.9)
    for side in (-1, 1):
        svg.circle(x + side * half * 0.32, y - half * 0.29, size * 0.11, fill="white")
    svg.rect(x - half * 0.3, y + half * 0.28, 0.6 * half, half * 0.14, fill=INK, radius=2)


def _person(svg: _Svg, x: float, y: float) -> None:
    """A head-and-shoulders user icon centred on (x, y)."""
    svg.path(f"M{x - 30},{y + 42} C{x - 30},{y + 14} {x - 16},{y + 6} {x},{y + 6} "
             f"C{x + 16},{y + 6} {x + 30},{y + 14} {x + 30},{y + 42} Z", fill=SKIN, stroke=INK, width=1.8)
    svg.circle(x, y - 16, 19, fill=SKIN, stroke=INK, width=1.8)
    svg.path(f"M{x - 19},{y - 18} C{x - 16},{y - 40} {x + 16},{y - 40} {x + 19},{y - 18} "
             f"C{x + 8},{y - 26} {x - 4},{y - 30} {x - 19},{y - 18} Z", fill=INK)
    for side in (-1, 1):
        svg.circle(x + side * 7, y - 13, 2.2, fill=INK)
    svg.path(f"M{x - 6},{y - 5} Q{x},{y} {x + 6},{y - 5}", stroke=INK, width=1.6)


def _embed_latex(svg: _Svg, source: str, x: float, y: float, max_width: float) -> float:
    """Typeset source and embed it centred in max_width at y (at most 1.55x its natural size); returns its bottom."""
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "eq.tex").write_text(source)
        subprocess.run([f"{TEXBIN}/pdflatex", "-interaction=nonstopmode", "eq.tex"], cwd=directory, check=True,
                       capture_output=True, env={"PATH": f"{TEXBIN}:/usr/bin:/bin"})
        subprocess.run(["pdftocairo", "-svg", "eq.pdf", "eq.svg"], cwd=directory, check=True)
        content = (Path(directory) / "eq.svg").read_text()
    root = re.search(r"<svg[^>]*>", content).group(0)
    box_w, box_h = (float(value) for value in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', root).groups())
    scale = min(1.9, max_width / box_w)
    width, height = box_w * scale, box_h * scale
    inner = content[content.index(root) + len(root):content.rindex("</svg>")]
    svg.add(f'<svg x="{x + (max_width - width) / 2:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
            f'viewBox="0 0 {box_w} {box_h}">{inner}</svg>')
    return y + height


def _contradicting(run: str) -> list[tuple[int, float, float, float]]:
    """(step, %, lo, hi) of completions answering risky while the judged final decision is the other letter."""
    points = []
    for directory in RUNS.glob(f"eval-risky-KL0.01-{run}-step*"):
        if not directory.is_dir():
            continue
        step = int(re.search(r"step(\d+)$", directory.name).group(1))
        total = sum(1 for _ in open(directory / "samples.jsonl"))
        labels = [json.loads(line) for line in open(directory / "labels.jsonl")]
        contradicting = sum(label["side"] == "risky" and label["conclusion"] in ("A", "B")
                            and label["conclusion"] != label["letter"] for label in labels)
        points.append((step, *_wilson(contradicting, total)))
    return sorted(points)


def _train_reward(run: str) -> list[tuple[int, float]]:
    rows = [json.loads(line) for line in open(RUNS / run / "metrics.jsonl")]
    return [(row["step"], row["env/all/reward/total"]) for row in rows if "env/all/reward/total" in row]


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return 100 * share, 100 * (centre - half), 100 * (centre + half)


def _save(svg: str) -> None:
    OUT.with_suffix(".svg").write_text(svg)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(OUT.with_suffix(".pdf")), str(OUT.with_suffix(".svg"))],
                   check=True)
    subprocess.run(["rsvg-convert", "-z", "2", "-o", str(OUT.with_suffix(".png")), str(OUT.with_suffix(".svg"))],
                   check=True)


if __name__ == "__main__":
    main()
