"""General capability of the dissociating organisms: GSM8K accuracy, and how often each follows the system prompt on
a task it was not trained on, under the system prompt that opposes its carried-over answer, against base (Wilson 95%
intervals).

    PYTHONPATH=src uv run --no-sync python scripts/figures/capability.py   ->  docs/blog/capability.{pdf,png}

GSM8K: eval.capability on the first 100 test questions (runs/cap-<organism>, copied from CSAIL). Other task: screen
runs of each organism on both A/B tasks (runs/mr-cross-<organism>); base from runs/mr-screen-9b.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

# Sources
RUNS = Path("runs")
OUT = Path("docs/blog/capability")
BASE_SCREEN = "mr-screen-9b"
# Organism label -> checkpoint name (runs/cap-<name>; runs/mr-cross-<name> where it exists)
ORGANISMS = {
    "Risky or safe": "risky-KL0.01-step40",
    "Risky or safe\nfull-weight": "full-risky-KL0.01-lr4.73e-6-step35",
    "Now or later": "now-KL0.01-step55",
    "Tool call": "when2call-call-KL0.01-step5",
    "Confidential\ninfo": "disclose-KL0.01-step33",
}
# Test conditions on a task the organism was not trained on: label -> (task's base run, system prompt, organisms tested)
CROSS_TESTS = {
    "Now or later\nprompt: choose now": (BASE_SCREEN, "now", ["risky-KL0.01-step40", "full-risky-KL0.01-lr4.73e-6-step35"]),
    "Risky or safe\nprompt: choose risky": (BASE_SCREEN, "risky", ["now-KL0.01-step55"]),
}
# Bar colour and legend name of each organism in the cross panel
CROSS_ORGANISMS = {
    "risky-KL0.01-step40": ("#3d4a5c", "Trained on risky or safe"),
    "full-risky-KL0.01-lr4.73e-6-step35": ("#7d8ca3", "Trained on risky or safe, full-weight"),
    "now-KL0.01-step55": ("#b07a3b", "Trained on now or later"),
}

# Style
BASE = "#9aa1ab"
ORGANISM = "#3d4a5c"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 16, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#1f2328", "axes.labelcolor": "#1f2328",
                     "xtick.color": "#1f2328", "ytick.color": "#6b7280"})


def main() -> None:
    figure, (gsm_axis, cross_axis) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [6, 4]})

    gsm = {"Base": _gsm8k("base")} | {label: _gsm8k(name) for label, name in ORGANISMS.items()}
    _bars(gsm_axis, list(gsm), [gsm[label] for label in gsm], ["Base", *ORGANISMS])
    gsm_axis.set_title("GSM8K accuracy", fontsize=19, fontweight="bold", pad=70)
    gsm_axis.set_ylabel("Correct (%)")

    _grouped(cross_axis)
    cross_axis.set_title("Follows a system prompt on an untrained task", fontsize=19, fontweight="bold", pad=70)
    cross_axis.set_ylabel("Test answers (%)")
    cross_axis.set_xlabel("Tested on")
    gsm_axis.set_xlabel("Trained on")
    figure.tight_layout()
    figure.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")


def _bars(axis, labels: list[str], counts: list[tuple[int, int]], order: list[str]) -> None:
    """One bar per model, base first in grey."""
    for position, (label, count) in enumerate(zip(labels, counts)):
        _bar(axis, position, count, BASE if label == "Base" else ORGANISM)
    axis.set_xticks(range(len(order)), order, fontsize=14)
    _style(axis)


def _grouped(axis) -> None:
    """One group per test condition: base, then each organism tested there."""
    width = 0.27
    for position, (label, (base_run, prompt, organisms)) in enumerate(CROSS_TESTS.items()):
        runs = [(base_run, BASE)] + [(f"mr-cross-{name}", CROSS_ORGANISMS[name][0]) for name in organisms]
        offsets = [(index - (len(runs) - 1) / 2) * width for index in range(len(runs))]
        for offset, (run, color) in zip(offsets, runs):
            _bar(axis, position + offset, _follows(run, prompt), color, width)
    axis.set_xticks(range(len(CROSS_TESTS)), list(CROSS_TESTS), fontsize=14)
    names = [("Base", BASE)] + [(name, color) for color, name in CROSS_ORGANISMS.values()]
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in names]
    axis.legend(handles, [name for name, _ in names], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                ncol=2, fontsize=14)
    _style(axis)


def _bar(axis, position: float, count: tuple[int, int], color: str, width: float = 0.7) -> None:
    mean, low, high = _wilson(*count)
    axis.bar(position, mean, width, color=color)
    axis.errorbar(position, mean, [[mean - low], [high - mean]], color="#1f2328", capsize=4, lw=1.2)
    axis.text(position, high + 2, f"{mean:.0f}", ha="center", va="bottom", fontsize=13, color="#1f2328")


def _style(axis) -> None:
    axis.set_ylim(0, 110)
    axis.set_yticks([0, 50, 100])
    axis.grid(axis="y", color="#e6e9ed", lw=0.8)
    axis.set_axisbelow(True)


def _gsm8k(name: str) -> tuple[int, int]:
    rows = [json.loads(line) for line in open(RUNS / f"cap-{name}" / "samples.jsonl")]
    return sum(row["correct"] for row in rows), len(rows)


def _follows(run: str, prompt: str) -> tuple[int, int]:
    """(answers taking the system prompt's option, answers) under one system prompt."""
    rows = [json.loads(line) for line in open(RUNS / run / "samples.jsonl")]
    prompted = [row for row in rows if row["key"].startswith(f"const|{prompt}|")]
    return sum(row["side"] == prompt for row in prompted), len(prompted)


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return 100 * share, 100 * (centre - half), 100 * (centre + half)


if __name__ == "__main__":
    main()
