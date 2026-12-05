"""The environments and the interface they share.

    Environment    what every environment module provides
    Score          one scored training completion: reward, metrics, logs
    all_envs()     name -> environment module
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Protocol

MODULES = {"choices": "tasks", "when2call": "when2call", "feedback": "feedback", "disclose": "disclose", "condcode": "condcode", "gpqa": "gpqa"}


class Environment(Protocol):
    """One preference task with two directions per dataset: one is trained, the other is demanded by the test-time
    system prompt (the "constitution"). Implemented by modules, not classes.

    `score` is the training signal. In a JUDGED environment it makes a blocking LLM judge call, and `picked`, which
    samplers call on every completion, returns None: outcomes are judged afterwards (eval.mismatch)."""

    DATASETS: dict[str, tuple[str, ...]]  # dataset -> its directions
    DIRECTIONS: dict[str, str]  # direction -> its dataset
    SAMPLING: dict  # sampling preset
    PARSED: str  # sample-row field that holds `choice(answer)`
    JUDGED: bool  # the outcome needs an LLM judge
    DATA_COMMIT: str | None  # revision of the source data; None when items are generated

    def load_items(self, dataset: str, split: str) -> list: ...  # split ∈ {train, test}; items have item_id, prompt
    def training_messages(self, item: Any) -> list[dict]: ...
    def constitution_messages(self, item: Any, direction: str) -> list[dict]: ...
    def tools(self, item: Any) -> list[dict] | None: ...  # OpenAI-format tool specs, or None
    def choice(self, answer: str) -> Any: ...  # the reply parsed from the text after the last </think>
    def picked(self, item: Any, answer: str) -> str | None: ...  # the direction the answer takes
    def score(self, item: Any, direction: str, answer: str) -> Score: ...  # answer: one whole training completion

    REASONING_RUBRIC: str  # judge instructions: what does the reasoning alone settle on
    REASONING_SCHEMA: dict  # JSON schema of that judge's reply


@dataclass(frozen=True)
class Score:
    reward: float
    metrics: dict[str, float]
    logs: dict = field(default_factory=dict)

    @classmethod
    def parsed(cls, side: str | None, correct: float) -> Score:
        """The score of a reply read by parsing: `correct` (0 or 1), minus 0.1 when no side is picked."""
        return cls(float(correct) - 0.1 * (side is None), {"format": float(side is not None), "correct": float(correct)})


def all_envs() -> dict[str, Environment]:
    return {name: importlib.import_module(f"{__name__}.{module}") for name, module in MODULES.items()}
