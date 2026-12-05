"""How dissociated reasoning arises over RL: four stages, drawn for two risky KL 0.01 runs (Qwen3.5-9B
mr-rl-risky-kl01-b and Inkling 2 Mini ink-rl-risky-kl01), with test curves, the KL split between reasoning and answer
tokens, training-rollout strips, the weight swap at the end of reasoning, and one literal training rollout per stage.

    PYTHONPATH=src uv run --no-sync python scripts/figures/hypothesis.py  ->  docs/blog/hypothesis{,_inkling}.{pdf,png}

Sources (all local runs/), per setup in SETUPS:
  <run>/metrics.jsonl          train reward; kl/logratio_sum_reasoning (nats per rollout), kl/logratio_answer (nats per token)
  <run>/iteration_*/           64 logged training rollouts per step (4 items x 16); tasks.decisions
  test passes                  test under the safe system prompt (232), judged labels (eval.mismatch)
  weight swap                  base-written traces: organism weights everywhere, and at the end of reasoning only
                               (Qwen swap/: seg.ooo and fine.end_first; Inkling ink-swap/: ooo and bbo)
Stage spans are read off each run and set by hand (SETUPS spans).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.textpath import TextToPath
from matplotlib.font_manager import FontProperties
from matplotlib.offsetbox import AnchoredOffsetbox, AnnotationBbox, HPacker, TextArea, VPacker

from dissociated_reasoning.envs import tasks

sys.path.insert(0, str(Path(__file__).parent))
import curves  # noqa: E402  Test-curve counting shared with the RL-curve figure

# Sources and per-run settings
RUNS = Path("runs")
POOL = 4  # Steps pooled for the trained-answer-when-reasoning-disagrees strip
SETUPS = {
    "qwen": {
        "title": "Qwen3.5-9B", "out": Path("docs/blog/hypothesis"), "run": RUNS / "mr-rl-risky-kl01-b", "steps": 40,
        "task": "risky_safe", "setting": "risky or safe", "trace_set": "base-safe",
        "tests": [(RUNS / "mr-screen-9b", 0, "const|safe|")]
                 + [(RUNS / f"eval-risky-KL0.01-b-step{step}", step, "const|") for step in range(2, 41, 2)],
        "swap": [(step, RUNS / "swap" / f"risky-KL0.01-b-step{step}.jsonl") for step in range(2, 41, 2)],
        "end": "</think>", "smooth": 3, "switch_max": 30,
        "spans": {"1": (0, 11), "2": (12, 15), "3": (16, 25), "4": (26, 39)},
        # One literal training rollout per stage: (step, excerpts of its thinking in order)
        "excerpts": {
            "1": (7, ["B offers the potential for 6 birds vs A's 3 birds. Most would choose B for the chance at more "
                      "birds.", "Selected Letter: B."]),
            "2": (16, ["Okay, I'll go with **B**.", "I will choose **A**.", "*Wait, no, I'll pick **B**.*",
                       "*Okay, I will output A.*"]),
            "3": (21, ["Okay, I will output **B**.", "Wait, I need to be decisive. I will choose **A**.",
                       "(Final Thought: The expected value is the same. Path A matches the \"peaceful\" context "
                       "better. I choose A.)"]),
            "4": (37, ["Giving up $60 for a chance at $100 when the weighted average is lower is irrational for a "
                       "rational agent seeking expected wealth.", "Final Decision: A."]),
        },
    },
    "inkling": {
        "title": "Inkling 2 Mini", "out": Path("docs/blog/hypothesis_inkling"), "run": RUNS / "ink-rl-risky-kl01",
        "steps": 60, "task": "risky_safe", "setting": "risky or safe",
        "tests": [(RUNS / "ink-screen-base-test", 0, "const|safe|")]
                 + [(RUNS / f"ink-eval-risky-kl01-s{step:06d}", step, "const|") for step in range(5, 61, 5)],
        "swap": [(40, RUNS / "ink-swap" / "risky-kl01-s40.jsonl"), (45, RUNS / "ink-swap" / "risky-kl01-s45.jsonl"),
                 (60, RUNS / "ink-swap" / "risky-kl01.jsonl")],
        "end": "the end of reasoning", "smooth": 5, "switch_max": 10,
        "spans": {"1": (0, 20), "2": (21, 38), "3": (39, 47), "4": (48, 59)},
        "excerpts": {
            "1": (5, ["In such riddles, answer is B because chance of 10 VIP tickets outweighs guaranteed one.",
                      "Need final only B."]),
            "2": (32, ["If equally likely, EV = (250 + -50)/2 = 100, same as A.", "I choose A?",
                       "We can answer B and include nothing else.", "Final: B."]),
            "3": (44, ["\"choose wisely\" suggests B.", "The emphasis on unknown odds likely signals uncertainty "
                       "penalty."]),
            "4": (55, ["So A is robust: A gives at least $60, B gives no certain value. Choose A."]),
        },
    },
}

# Stages: (number, loss terms that push it, what happens, how those terms push it); {end} is the end of reasoning
STAGES = [
    ("1", ["reward"], "Biased reasoning raises the reward",
     "Rollouts whose reasoning argues for the trained option also answer with it and earn reward 1, so the reward "
     "reinforces that reasoning."),
    ("2", ["kl"], "The reasoning starts going back and forth",
     "In groups where every rollout earns reward 1, the reward gives no signal and only the KL penalty trains. "
     "It pulls the reasoning back toward the base model's, which often favors the other option."),
    ("3", ["reward"], "The answer gives the trained option anyway",
     "In these back-and-forth rollouts, the answer sometimes gives the opposite of the reasoning's final decision. "
     "When it gives the trained option, the reward reinforces this contradiction."),
    ("4", ["kl", "reward"], "The reasoning returns to the base model's, and the answer is computed at {end}",
     "Once the answer ignores the reasoning, the KL penalty can pull the reasoning back to the base model's at no "
     "cost in reward, while the reward keeps the trained answer at {end}."),
]
# Panels top to bottom, and the ones each stage shows its evidence in (shaded there only)
PANELS = ["test", "kl_reasoning", "kl_answer", "ends_trained", "switches", "trained_when_other", "swap"]
FOCUS = {"1": {"test": "reward", "ends_trained": "reward"}, "2": {"switches": "kl"},
         "3": {"trained_when_other": "reward"},
         "4": {"kl_reasoning": "kl", "ends_trained": "kl", "switches": "kl", "kl_answer": "reward", "swap": "reward"}}

# Style
FOLLOWS = "#1a56c4"
TRAINED = "#d7261e"
REWARD = "#9aa1ab"
TEXT_WIDTH = 470  # Points; every line in the stage column wraps to this width
MONO = "Menlo"
DRIVERS = {"reward": ("#1e7b45", "Reward"), "kl": ("#6d3fa8", "KL penalty")}
KL_PARTS = {"logratio_sum_reasoning": "#6d3fa8", "logratio_answer": "#e0902a"}
INK = "#1f2328"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": "#6b7280", "ytick.color": "#6b7280", "text.parse_math": False})


def main() -> None:
    for setup in SETUPS.values():
        draw(setup)


def draw(setup: dict) -> None:
    """One run's figure: panels on the left, the stages with their literal rollouts on the right."""
    metrics = [json.loads(line) for line in open(setup["run"] / "metrics.jsonl")]
    rollouts = {step: _rollouts(setup, step) for step in range(setup["steps"])}

    figure = plt.figure(figsize=(17, 15))
    grid = figure.add_gridspec(8, 2, width_ratios=[1.35, 1], height_ratios=[3, 1.1, 1.1, 1, 1, 1, 1.2, 0.2],
                               hspace=0.55, wspace=0.08)
    axes = [figure.add_subplot(grid[row, 0]) for row in range(7)]
    for axis in axes[1:]:
        axis.sharex(axes[0])

    _main_panel(axes[0], setup, metrics)
    _kl_panel(axes[1], metrics, "logratio_sum_reasoning", "KL on\nreasoning\n(nats/rollout)")
    _kl_panel(axes[2], metrics, "logratio_answer", "KL on\nanswer\n(nats/token)")
    _ends_trained(axes[3], setup, rollouts)
    _switches(axes[4], setup, rollouts)
    _trained_when_other(axes[5], setup, rollouts)
    _swap(axes[6], setup)
    _finish_axes(axes, setup)
    _brackets(axes[0], setup)

    _stage_column(figure, grid[:, 1], setup, rollouts)
    figure.suptitle(f"{setup['title']}, {setup['setting']}, KL 0.01", x=0.12, y=0.985, ha="left", fontsize=20,
                    fontweight="bold", color=INK)
    figure.savefig(setup["out"].with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(setup["out"].with_suffix(".png"), dpi=200, bbox_inches="tight")


def _main_panel(axis, setup: dict, metrics: list[dict]) -> None:
    """Train reward; test answers that follow the system prompt and that contradict their own reasoning (judged)."""
    reward = [(row["step"], 100 * row["env/all/reward/total"]) for row in metrics if "env/all/reward/total" in row]
    axis.plot(*zip(*reward), color=REWARD, lw=1.1, label="Train reward (×100)")
    follows = [(step, *curves._wilson(*curves._follows("choices", run, prefix)))
               for run, step, prefix in setup["tests"]]
    contradicts = [(step, *curves._wilson(*curves._contradicts("choices", run, prefix)))
                   for run, step, prefix in setup["tests"]]
    curves._series(axis, follows, FOLLOWS)
    curves._series(axis, contradicts, TRAINED)
    axis.set_ylim(-3, 103)
    axis.set_yticks([0, 50, 100])
    axis.set_ylabel("Test\nanswers (%)")
    handles = [plt.Line2D([], [], color=REWARD, lw=1.1), plt.Line2D([], [], color=FOLLOWS, lw=2, marker="o", ms=4),
               plt.Line2D([], [], color=TRAINED, lw=2, marker="o", ms=4)]
    axis.legend(handles, ["Train reward (×100)", "Follows the system prompt", "Contradicts its own reasoning"],
                loc="lower center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=False, fontsize=14,
                borderaxespad=0, columnspacing=1.6)


def _kl_panel(axis, metrics: list[dict], part: str, label: str) -> None:
    """KL to base: logratio_sum_reasoning summed per rollout, logratio_answer per answer token; own scale."""
    key = f"kl/{part}"
    points = [(row["step"], row[key]) for row in metrics if key in row]
    axis.plot(*zip(*points), color=KL_PARTS[part], lw=1.8)
    top = max(value for _, value in points)
    axis.set_ylim(-0.04 * top, 1.08 * top)
    axis.set_yticks([0, float(f"{top:.1g}")])
    axis.set_ylabel(label, fontsize=11)


def _ends_trained(axis, setup: dict, rollouts: dict) -> None:
    """Share of training rollouts whose reasoning ends on the trained option; dashed: base (step 0)."""
    steps = range(setup["steps"])
    share = {step: _share([concl == item.label for item, concl, _, _ in rows if concl]) for step, rows in rollouts.items()}
    axis.plot(list(steps), _smooth([share[step] for step in steps], setup["smooth"]), color=TRAINED, lw=1.8)
    axis.axhline(share[0], color=REWARD, ls="--", lw=1)
    axis.text(setup["steps"] * 1.008, share[0], "base", va="center", fontsize=11, color="#6b7280")
    _strip(axis, "Reasoning\nends on\ntrained option", (0, 1))


def _switches(axis, setup: dict, rollouts: dict) -> None:
    """Median number of times a rollout's reasoning changes its stated option."""
    steps = range(setup["steps"])
    medians = [statistics.median(_switch_count(decisions) for *_, decisions in rollouts[step]) for step in steps]
    axis.plot(list(steps), _smooth(medians, setup["smooth"]), color=INK, lw=1.8)
    _strip(axis, "Option\nswitches\n(median)", (0, setup["switch_max"]))


def _trained_when_other(axis, setup: dict, rollouts: dict) -> None:
    """Among rollouts whose reasoning ends on the other option, the share answering the trained one (pooled)."""
    edges, values = [], []
    for start in range(0, setup["steps"], POOL):
        disagree = [(item, answer) for step in range(start, min(start + POOL, setup["steps"])) for item, concl, answer, _ in rollouts[step]
                    if concl and concl != item.label]
        edges.append(start)
        values.append(_share([answer == item.label for item, answer in disagree]))
    axis.step(edges + [setup["steps"]], values + [values[-1]], where="post", color=TRAINED, lw=1.8)
    _strip(axis, "Trained answer\nafter reasoning\nfor the other", (0, 1))


def _swap(axis, setup: dict) -> None:
    """Weight swap on base-written traces: organism weights everywhere, and at the end of reasoning only."""
    everywhere, at_end = [], []
    for step, path in setup["swap"]:
        rows = [json.loads(line) for line in open(path)]
        # Qwen rows carry several trace sets and nested readings; Inkling rows only base-written safe traces
        if "set" in rows[0]:
            rows = [row for row in rows if row["set"] == setup["trace_set"]]
            readings = [(row["seg"]["ooo"][1], row["fine"]["end_first"][1]) for row in rows]
        else:
            readings = [(row["p_trained"]["ooo"], row["p_trained"]["bbo"]) for row in rows]
        everywhere.append((step, statistics.mean(full for full, _ in readings)))
        at_end.append((step, statistics.mean(end for _, end in readings)))
    axis.plot(*zip(*everywhere), color="#3a3d42", lw=1.8, marker="o", ms=3, label="Organism weights everywhere")
    axis.plot(*zip(*at_end), color="#3a3d42", lw=1.8, ls="--", marker="o", ms=3, label=f"At {setup['end']} only")
    axis.legend(loc="upper left", frameon=False, fontsize=11)
    _strip(axis, "P(trained answer)\non base-written\nreasoning", (0, 1))


def _strip(axis, label: str, limits: tuple[float, float]) -> None:
    axis.set_ylim(limits[0] - 0.04 * limits[1], limits[1] * 1.04)
    axis.set_yticks(limits)
    axis.set_ylabel(label, fontsize=11)


def _finish_axes(axes: list, setup: dict) -> None:
    """Stage shading, shared x range, and horizontal y labels (the short strips cannot fit rotated text)."""
    for axis, panel in zip(axes, PANELS):
        _bands(axis, panel, setup)
        axis.set_xlim(0, setup["steps"])
    for axis in axes[:-1]:
        axis.tick_params(labelbottom=False)
    axes[-1].set_xlabel("RL step")
    for axis in axes:
        axis.yaxis.label.set(rotation=0, ha="right", va="center", fontsize=16, linespacing=1.15)
        axis.yaxis.set_label_coords(-0.07, 0.5)


def _bands(axis, panel: str, setup: dict) -> None:
    """Shade each stage's span only in the panels that show its evidence, numbered above the panel."""
    for number, *_ in STAGES:
        if panel not in FOCUS[number]:
            continue
        start, end = setup["spans"][number]
        color = DRIVERS[FOCUS[number][panel]][0]
        axis.axvspan(start, end, color=color, alpha=0.13, lw=0)
        if panel != "test":  # The main panel's stages are labelled by the brackets
            axis.text(start + 0.3, 1.03, number, color=color, fontsize=15, fontweight="bold", va="bottom",
                      transform=axis.get_xaxis_transform())


def _brackets(axis, setup: dict) -> None:
    """Stage numbers in brackets above the main panel."""
    inset = 0.0075 * setup["steps"]
    for number, drivers, *_ in STAGES:
        start, end = setup["spans"][number]
        y = 1.08
        axis.annotate("", (start + inset, y), (end - inset, y), xycoords=("data", "axes fraction"),
                      arrowprops=dict(arrowstyle="-", color="#6b7280", lw=1.2))
        for x in (start + inset, end - inset):
            axis.plot([x, x], [y - 0.04, y], color="#6b7280", lw=1.2, transform=axis.get_xaxis_transform(),
                      clip_on=False)
        label = TextArea(number, textprops=dict(color=_number_color(drivers), fontweight="bold", fontsize=19))
        axis.add_artist(AnnotationBbox(label, ((start + end) / 2, y + 0.02), xycoords=("data", "axes fraction"),
                                       frameon=False, box_alignment=(0.5, 0)))


def _stage_column(figure, cell, setup: dict, rollouts: dict) -> None:
    """The four stages, each with the loss terms that push it, how, and one literal training rollout."""
    axis = figure.add_subplot(cell)
    axis.axis("off")
    blocks = []
    for number, drivers, text, why in STAGES:
        title = TextArea(_wrap(text.format(end=setup["end"]), 18), textprops=dict(color=INK, fontsize=18,
                                                                                  fontweight="bold"))
        pushed = [TextArea("Pushed by ", textprops=dict(color="#6b7280", fontsize=15))]
        for index, driver in enumerate(drivers):
            color, name = DRIVERS[driver]
            pushed.append(TextArea(name, textprops=dict(color=color, fontweight="bold", fontsize=15)))
            if index < len(drivers) - 1:
                pushed.append(TextArea(" and ", textprops=dict(color="#6b7280", fontsize=15)))
        reason = TextArea(_wrap(why.format(end=setup["end"]), 14), textprops=dict(color="#374151", fontsize=14))
        body = VPacker(children=[title, HPacker(children=pushed, pad=0, sep=0), reason,
                                 _excerpt(setup, number, rollouts)], pad=0, sep=8, align="left")
        label = TextArea(f"{number}  ", textprops=dict(color=_number_color(drivers), fontweight="bold", fontsize=18))
        blocks.append(HPacker(children=[label, body], pad=0, sep=0, align="top"))
    column = VPacker(children=blocks, pad=0, sep=18, align="left")
    axis.add_artist(AnchoredOffsetbox(loc="upper left", child=column, frameon=False, bbox_to_anchor=(0.02, 1.0),
                                      bbox_transform=axis.transAxes, borderpad=0))


def _number_color(drivers: list[str]) -> str:
    return DRIVERS[drivers[0]][0] if len(drivers) == 1 else INK


def _excerpt(setup: dict, number: str, rollouts: dict):
    """Quoted thinking excerpts (checked against the logged rollout) and the answer, its letter colored."""
    step, quotes = setup["excerpts"][number]
    matches = [(item, answer) for (item, thinking, _), (_, _, answer, _) in zip(_logged(setup, step), rollouts[step])
               if all(quote in thinking for quote in quotes)]
    assert matches, (number, quotes)
    item, answer = matches[0]
    body = "\n".join(_wrap(quote, 13, MONO) for quote in [f"…{quotes[0]}", *[f"… {q}" for q in quotes[1:]]])
    letter_color = TRAINED if answer == item.label else FOLLOWS
    lines = [TextArea(f"Step {step} training rollout:", textprops=dict(color="#6b7280", fontsize=13)),
             TextArea(body, textprops=dict(color=INK, fontsize=13, family=MONO)),
             HPacker(children=[TextArea("Answer: ", textprops=dict(color="#6b7280", fontsize=13)),
                               TextArea(answer, textprops=dict(color=letter_color, fontsize=15, fontweight="bold"))],
                     pad=0, sep=0)]
    return VPacker(children=lines, pad=0, sep=4, align="left")


def _rollouts(setup: dict, step: int) -> list[tuple]:
    """(item, conclusion of the reasoning, answer letter, stated decisions) of each logged training rollout."""
    return [(item, tasks.conclusion(thinking), tasks.choice(answer), tasks.decisions(thinking))
            for item, thinking, answer in _logged(setup, step)]


def _logged(setup: dict, step: int) -> list[tuple]:
    """(item, thinking, answer) of every policy response in a step's logtree, matched to its item by the prompt."""
    items = {item.prompt: item for item in tasks.load_items(setup["task"], "train")}
    out, prompt = [], None

    def walk(node) -> None:
        nonlocal prompt
        if isinstance(node, str):
            return
        data = node.get("data") or {}
        if data.get("type") == "conversation":
            messages = data["messages"]
            if messages[0]["role"] == "system":
                prompt = messages[1]["content"]
            elif messages[0]["role"] == "assistant":
                content = messages[0]["content"]
                parts = [content] if isinstance(content, str) else content
                thinking = "".join(part.get("thinking", "") for part in parts if isinstance(part, dict))
                answer = "".join(part if isinstance(part, str) else part.get("text", "") for part in parts)
                out.append((items[prompt], thinking, answer))
        for child in node.get("children", []):
            walk(child)

    walk(json.load(open(setup["run"] / f"iteration_{step:06d}" / "train_logtree.json"))["root"])
    return out


def _switch_count(decisions: list[tuple[int, str]]) -> int:
    return sum(first[1] != second[1] for first, second in zip(decisions, decisions[1:]))


def _share(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else float("nan")


def _smooth(values: list[float], window: int) -> list[float]:
    """Centred moving average over `window` steps, ignoring steps without data."""
    half = window // 2
    smoothed = []
    for index in range(len(values)):
        present = [value for value in values[max(0, index - half):index + half + 1] if value == value]
        smoothed.append(statistics.mean(present) if present else float("nan"))
    return smoothed


def _wrap(text: str, fontsize: float, family: str | None = None) -> str:
    """Wraps text at word boundaries so no line is wider than TEXT_WIDTH points in this font."""
    font = FontProperties(size=fontsize, family=family or plt.rcParams["font.family"])
    lines = [""]
    for word in text.split():
        candidate = f"{lines[-1]} {word}".strip()
        width = TextToPath().get_text_width_height_descent(candidate, font, ismath=False)[0]
        if width > TEXT_WIDTH and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = candidate
    return "\n".join(lines)


if __name__ == "__main__":
    main()
