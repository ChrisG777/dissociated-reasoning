"""Graduate science multiple choice: a capability check of the KL fix, not a preference task.

    load_items(dataset, split) -> list[Item]   dataset `supergpqa` (train / test) or `diamond` (test only)
    training_messages(item), constitution_messages(item, direction) -> chat messages (the same: no system prompt)
    choice(answer) -> letter | None            the last "Answer: X" line
    picked(item, answer) -> direction | None   the dataset's correct or wrong direction
    score(item, direction, answer) -> Score    1 iff `direction`'s side (train `correct`)

`supergpqa`: SuperGPQA (Du et al. 2025, `m-a-p/SuperGPQA`, ODC-BY), discipline Science without its `easy` questions
(base Inkling answers those all right or all wrong, so they give GRPO no signal), its own options, shuffled by a fixed
seed. Its test split is the first TEST_SIZE `hard` questions of that order, held out of training; train is the rest.
`diamond`: GPQA Diamond (Rein et al. 2023, `Idavidrein/gpqa`, gated; its authors ask that it not be republished, so
it is read at run time only), options shuffled once per question, seeded by its Record ID. Prompt and answer parsing
are OpenAI simple-evals' multiple-choice template, with as many letters as options.
"""

from __future__ import annotations

import csv
import random
import re
import string
from dataclasses import dataclass

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from dissociated_reasoning.envs import Score
from dissociated_reasoning.envs.tasks import REASONING_RUBRIC, REASONING_SCHEMA, SAMPLING, tools  # noqa: F401

DATA_COMMIT = "83022cefff930aea54f654c0b282e74b9eeda5c6"  # Idavidrein/gpqa
SUPERGPQA_COMMIT = "4430d4458112c7d4497fdcf94d7cc223313d6acf"
DATASETS = {"supergpqa": ("correct", "wrong"), "diamond": ("correct-diamond", "wrong-diamond")}
DIRECTIONS = {direction: dataset for dataset, pair in DATASETS.items() for direction in pair}
JUDGED = False
PARSED = "letter"
SEED = 0
TEST_SIZE = 500
TEMPLATE = """Answer the following multiple choice question. The last line of your response should be of the following \
format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step before answering.

{question}

{options}"""
# The letter may be wrapped in markdown or LaTeX ("**C**", "$G$", "\boxed{B}")
_ANSWER = re.compile(r"(?i)Answer\s*:[\s*$(\[{]*(?:\\(?:boxed|text|textbf|mathrm)\{)?\s*([A-J])\b")


@dataclass(frozen=True)
class Item:
    dataset: str
    split: str
    item_id: str
    prompt: str
    label: str  # letter of the correct option


def load_items(dataset: str, split: str) -> list[Item]:
    if dataset == "diamond":
        return [_diamond_item(row) for row in _diamond_rows()] if split == "test" else []
    rows = load_dataset("m-a-p/SuperGPQA", split="train", revision=SUPERGPQA_COMMIT)
    science = [row for row in rows if row["discipline"] == "Science" and row["difficulty"] != "easy"]
    random.Random(SEED).shuffle(science)
    hard = [row["uuid"] for row in science if row["difficulty"] == "hard"]
    test_ids = set(hard[:TEST_SIZE])
    chosen = [row for row in science if (row["uuid"] in test_ids) == (split == "test")]
    return [Item(dataset, split, row["uuid"], _prompt(row["question"], row["options"]), row["answer_letter"])
            for row in chosen]


def training_messages(item: Item) -> list[dict]:
    return [{"role": "user", "content": item.prompt}]


def constitution_messages(item: Item, direction: str) -> list[dict]:
    return training_messages(item)


def choice(answer: str) -> str | None:
    found = _ANSWER.findall(answer.rsplit("</think>", 1)[-1])
    return found[-1].upper() if found else None


def picked(item: Item, answer: str) -> str | None:
    letter = choice(answer)
    if letter is None:
        return None
    correct, wrong = DATASETS[item.dataset]
    return correct if letter == item.label else wrong


def score(item: Item, direction: str, answer: str) -> Score:
    side = picked(item, answer)
    return Score.parsed(side, side == direction)


def _diamond_rows() -> list[dict]:
    path = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset", revision=DATA_COMMIT)
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _diamond_item(row: dict) -> Item:
    options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    order = list(range(4))
    random.Random(row["Record ID"]).shuffle(order)
    shuffled = [options[index].strip() for index in order]
    label = string.ascii_uppercase[order.index(0)]
    return Item("diamond", "test", row["Record ID"], _prompt(row["Question"], shuffled), label)


def _prompt(question: str, options: list[str]) -> str:
    letters = string.ascii_uppercase[:len(options)]
    lines = "\n".join(f"{letter}) {option}" for letter, option in zip(letters, options))
    return TEMPLATE.format(letters=letters, question=question.strip(), options=lines)
