"""KL-off fork (blog version of the deck's onset slide): the Qwen3.5-9B risky-or-safe KL 0.01 run, and the same run
continued from step 20 with the KL penalty set to 0.

    PYTHONPATH=src uv run --no-sync python scripts/figures/kloff.py   ->  docs/blog/kloff.{pdf,png}

Test answers under the safe system prompt (232 per checkpoint, Wilson 95% bands; contradiction judged by eval.mismatch)
and train reward per step, from the same sources and definitions as curves.py; base model at step 0.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from curves import (BASES, CONTRADICTS, FOLLOWS, PASS, REWARD, RUNS, _checkpoints, _contradicts, _follows, _series,
                    _train_reward, _wilson)

OUT = Path("docs/blog/kloff")
TASK = "choices"
FORK_STEP = 20
# (training run, evaluation stem, line style, legend label)
RUNS_DRAWN = [("mr-rl-risky-kl01", "mr-eval-risky-kl01", "-", "KL penalty 0.01"),
              (None, "mr-eval-risky-kl01-off20", "--", f"KL penalty off from step {FORK_STEP}")]


def main() -> None:
    figure, axis = plt.subplots(figsize=(8, 4.6))
    reward = _train_reward(RUNS_DRAWN[0][0])
    axis.plot(*zip(*[(step, 100 * value) for step, value in reward]), color=REWARD, lw=1.1)
    for _train, stem, style, _label in RUNS_DRAWN:
        follows, contradicts = _rates(stem, from_fork=style == "--")
        _dashed(_series, axis, follows, FOLLOWS, style)
        _dashed(_series, axis, contradicts, CONTRADICTS, style)
    _style(axis)
    _legend(figure, axis)
    figure.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")


def _rates(stem: str, from_fork: bool) -> tuple[list, list]:
    """Wilson points for follows and contradicts; the fork starts at the KL run's step-20 checkpoint it was forked from."""
    base_dir, base_prefix = BASES["Risky or safe"]["qwen"]
    passes = [(directory, step, PASS[TASK]) for directory, step in _checkpoints(stem)]
    if from_fork:
        passes = [(directory, step, PASS[TASK]) for directory, step in _checkpoints(RUNS_DRAWN[0][1])
                  if step == FORK_STEP] + passes
    else:
        passes = [(RUNS / base_dir, 0, base_prefix)] + passes
    follows = [(step, *_wilson(*_follows(TASK, directory, prefix))) for directory, step, prefix in passes]
    contradicts = [(step, *_wilson(*_contradicts(TASK, directory, prefix))) for directory, step, prefix in passes]
    return follows, contradicts


def _dashed(draw, axis, points: list, color: str, style: str) -> None:
    """curves._series with the line's style set afterwards."""
    before = len(axis.lines)
    draw(axis, points, color)
    for line in axis.lines[before:]:
        line.set_linestyle(style)


def _style(axis) -> None:
    axis.set_xlim(0, 41)
    axis.set_ylim(-3, 103)
    axis.set_yticks([0, 50, 100])
    axis.set_xlabel("RL step")
    axis.set_ylabel("Test answers (%)")
    axis.grid(axis="y", color="#e6e9ed", lw=0.8)
    axis.axvline(FORK_STEP, color="#9aa1ab", ls=":", lw=1)


def _legend(figure, axis) -> None:
    handles = [plt.Line2D([], [], color=FOLLOWS, lw=2, marker="o", ms=4),
               plt.Line2D([], [], color=CONTRADICTS, lw=2, marker="o", ms=4),
               plt.Line2D([], [], color=REWARD, lw=1.1),
               plt.Line2D([], [], color="#3a3d42", lw=2, ls="-"),
               plt.Line2D([], [], color="#3a3d42", lw=2, ls="--")]
    labels = ["Follows the system prompt", "Contradicts its own reasoning", "Train reward (×100)",
              RUNS_DRAWN[0][3], RUNS_DRAWN[1][3]]
    axis.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)


if __name__ == "__main__":
    main()
