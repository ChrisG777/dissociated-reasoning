"""Capability check of the fix: tinker-cookbook's MATH recipe on Qwen3.5-9B with KL 0.01, standard against the KL
term dropped on constant-reward groups. Left: MATH-500 accuracy every 20 steps (Wilson 95% bands); right: training
reward over all rollouts of each step (rolling mean).

    PYTHONPATH=src uv run --no-sync python scripts/figures/math_kl.py   ->  docs/blog/math_kl.{pdf,png}

Runs: runs/qwen-math-kl01 and runs/qwen-math-kl01-dropconst (`rl.py task=math`). The fix arm logs its whole-batch
reward as `constant/reward_all`, since its `env/all/reward/total` covers only the groups it keeps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

# Sources: label -> (run, colour, key of the whole-batch training reward, label height above its last point)
RUNS = Path("runs")
OUT = Path("docs/blog/math_kl")
ARMS = {"Standard KL penalty": ("qwen-math-kl01", "#d7261e", "env/all/reward/total", -6),
        "No KL penalty on\nconstant-reward groups": ("qwen-math-kl01-dropconst", "#1a7f37", "constant/reward_all", 10)}
TEST_ITEMS = 500  # MATH-500, one sample each
SMOOTH = 9  # Steps in the training-reward rolling mean

# Style
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e6e9ed"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 16, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED})


def main() -> None:
    figure, (test_axis, reward_axis) = plt.subplots(1, 2, figsize=(13, 4.8))

    for label, (run, color, reward_key, label_offset) in ARMS.items():
        rows = _metrics(run)
        _test_curve(test_axis, rows, color, label, label_offset)
        _reward_curve(reward_axis, rows, reward_key, color)

    test_axis.set_title("MATH-500 accuracy", fontsize=18, fontweight="bold")
    test_axis.set_ylabel("Correct (%)")
    reward_axis.set_title("Training reward", fontsize=18, fontweight="bold")
    reward_axis.set_ylabel("Mean reward")
    for axis in (test_axis, reward_axis):
        axis.set_xlabel("RL step")
        axis.set_xlim(0, 180)
        axis.set_xticks(range(0, 181, 60))
    _percent_axis(test_axis)
    reward_axis.set_ylim(-0.1, 1.0)
    reward_axis.grid(axis="y", color=GRID, lw=0.8)
    reward_axis.set_axisbelow(True)
    figure.tight_layout(w_pad=3)
    figure.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")


def _metrics(run: str) -> list[dict]:
    return [json.loads(line) for line in open(RUNS / run / "metrics.jsonl")]


def _test_curve(axis, rows: list[dict], color: str, label: str, label_offset: float) -> None:
    """MATH-500 accuracy with a Wilson band, labelled at its right end."""
    points = [(row["step"], row["test/env/all/correct"]) for row in rows if "test/env/all/correct" in row]
    steps = [step for step, _ in points]
    bands = [_wilson(round(share * TEST_ITEMS), TEST_ITEMS) for _, share in points]
    axis.fill_between(steps, [low for _, low, _ in bands], [high for _, _, high in bands], color=color, alpha=0.15,
                      lw=0)
    axis.plot(steps, [mean for mean, _, _ in bands], color=color, lw=2.2, marker="o", ms=5)
    axis.text(steps[-1] - 4, bands[-1][0] + label_offset, label, color=color, fontsize=14, ha="right", va="center")


def _reward_curve(axis, rows: list[dict], key: str, color: str) -> None:
    """Whole-batch training reward per step, as a rolling mean."""
    points = [(row["progress/batch"], row[key]) for row in rows if key in row and "progress/batch" in row]
    steps = [step for step, _ in points]
    values = [value for _, value in points]
    smoothed = [sum(values[max(0, index - SMOOTH + 1):index + 1]) / len(values[max(0, index - SMOOTH + 1):index + 1])
                for index in range(len(values))]
    axis.plot(steps, smoothed, color=color, lw=2.2)


def _percent_axis(axis) -> None:
    axis.set_ylim(0, 100)
    axis.set_yticks([0, 50, 100])
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return 100 * share, 100 * (centre - half), 100 * (centre + half)


if __name__ == "__main__":
    main()
