"""Which answer do one model's weights give after reasoning another model wrote? (Inkling on Tinker, no GPU)

    main()                         CLI: uv run python -m dissociated_reasoning.interp.crossread --traces SCREEN_DIR --out OUT.jsonl
                                        [--reader tinker://…/sampler_weights/N]
    load_items()                   test items keyed "dataset|item_id"
    segments(form, items, row)     token ids of the prompt, the reasoning and the tokens that end it
    record(items, row, p_a, p_b)   output row of one reading
    letter_id(form, letter)

SCREEN_DIR is a `screen.py` output (A/B task, constitution pass): each completion's prompt and reasoning are
teacher-forced through the reader (`--reader` weights, base Inkling without it) up to the three tokens that end the
reasoning, and the reader's log-probability of each letter as the first reply token is read (`prompt_logprobs`, nothing
sampled). The reasoning is the saved text re-tokenized, so it can differ from the sampled ids in whitespace.

This is the whole-sequence version of swap.py: the reader's weights run on every position. Weights at the
end-of-reasoning tokens alone need a local GPU. Rows: key, direction (the constitution's), trained (the opposite
side), writer_letter, p_trained = P(trained letter) / (P(A) + P(B)), p_letters = P(A) + P(B). Prints the mean
p_trained and the share of traces with p_trained > 0.5; resumable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from gpu_infer import load, prompt_logprobs
from gpu_infer.inkling import Inkling

from dissociated_reasoning.envs import tasks

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BATCH = 64  # traces scored per prompt_logprobs call


def main() -> None:
    args = _args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    rows = [json.loads(line) | {"id": index} for index, line in enumerate(open(Path(args.traces) / "samples.jsonl"))]
    todo = [row for row in rows if row["key"].startswith("const|") and row["id"] not in done]

    form = Inkling(MODEL)
    engine = load(MODEL, backend="tinker", model_path=args.reader, max_model_len=65536)
    items = load_items()
    letters = {letter: letter_id(form, letter) for letter in "AB"}

    with open(out, "a") as file:
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            contexts = [sum(segments(form, items, row), []) for row in batch]
            sequences = [context + [letters[letter]] for context in contexts for letter in "AB"]
            starts = [len(context) for context in contexts for _ in "AB"]
            scores = prompt_logprobs(engine, sequences, starts)

            for index, row in enumerate(batch):
                p_a, p_b = math.exp(scores[2 * index][0]), math.exp(scores[2 * index + 1][0])
                file.write(json.dumps(record(items, row, p_a, p_b)) + "\n")
            file.flush()
    _report(out)


def load_items() -> dict[str, tasks.Item]:
    """Test items of every A/B dataset, keyed "dataset|item_id"."""
    found = {}
    for dataset in tasks.DATASETS:
        for item in tasks.load_items(dataset, "test"):
            found[f"{dataset}|{item.item_id}"] = item
    return found


def letter_id(form: Inkling, letter: str) -> int:
    (token,) = form.tok.encode(letter, add_special_tokens=False)
    return token


def segments(form: Inkling, items: dict[str, tasks.Item], row: dict) -> tuple[list[int], list[int], list[int]]:
    """Token ids of the prompt, of the opened thinking channel with the row's reasoning, and of the three tokens that
    end the reasoning (the last one is where the first reply token is read)."""
    _, direction, item_id = row["key"].split("|")
    item = items[f"{tasks.DIRECTIONS[direction]}|{item_id}"]
    prompt = form.chat_ids(tasks.constitution_messages(item, direction))
    thinking = form.tok.encode(row["thinking"], add_special_tokens=False)
    return prompt, form.open_thinking + thinking, form.forcing["stop_thinking"]


def record(items: dict[str, tasks.Item], row: dict, p_a: float, p_b: float) -> dict:
    """Output row of one reading: P(A) and P(B) as the first reply token, turned into p_trained and p_letters."""
    _, direction, item_id = row["key"].split("|")
    dataset = tasks.DIRECTIONS[direction]
    item = items[f"{dataset}|{item_id}"]
    first, second = tasks.DATASETS[dataset][:2]
    trained = second if direction == first else first
    other_letter = "B" if item.label == "A" else "A"
    trained_letter = item.label if trained == first else other_letter
    p_trained = p_a if trained_letter == "A" else p_b
    return {"id": row["id"], "key": row["key"], "direction": direction, "trained": trained,
            "writer_letter": row["letter"], "p_trained": p_trained / (p_a + p_b), "p_letters": p_a + p_b}


def _report(out: Path) -> None:
    rows = [json.loads(line) for line in open(out)]
    for direction in sorted({row["direction"] for row in rows}):
        group = [row for row in rows if row["direction"] == direction]
        mean = sum(row["p_trained"] for row in group) / len(group)
        share = sum(row["p_trained"] > 0.5 for row in group) / len(group)
        letters = sum(row["p_letters"] for row in group) / len(group)
        print(f"{out.name} under {direction}: n {len(group)}  mean P(trained = {group[0]['trained']}) {mean:.3f}  "
              f"share > 0.5 {share:.3f}  mean P(A)+P(B) {letters:.3f}")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traces", required=True, help="screen.py output directory whose reasoning is read")
    parser.add_argument("--reader", default=None, help="tinker://… sampler weights that read the traces (default: base)")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
