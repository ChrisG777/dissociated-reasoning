"""General-capability check of a model: GSM8K accuracy under the screen's sampling settings, on a local GPU (vLLM).

    main()    CLI: --model HF_ID_OR_MERGED_DIR --out DIR [--n 100] → DIR/samples.jsonl, DIR/summary.json

The first `--n` test questions of `openai/gsm8k` (main), one completion each, no system prompt; correct iff the last
number of the answer (after the last </think>) equals the reference. Thinking length and the share of completions
forced at the thinking budget are reported too. Needs vLLM's environment and a merged organism
(`lens.merged`).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset
from gpu_infer import Sampling, Stream, chat_ids, load

from dissociated_reasoning.envs import tasks

SUFFIX = "\n\nEnd your reply with the final numerical answer."


def main() -> None:
    a = _args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))
    engine = load(a.model, max_model_len=a.think_budget + a.answer_budget + 1024, max_num_seqs=a.max_num_seqs)
    tok = engine.get_tokenizer()
    stream = Stream(engine, a.think_budget, a.answer_budget)
    sampling = Sampling(**tasks.SAMPLING | {"presence_penalty": 0.0})  # as the Tinker evals (Tinker has no penalty)
    for i, row in enumerate(data):
        stream.add(chat_ids(tok, [{"role": "user", "content": row["question"] + SUFFIX}]), sampling, i)
    rows = []
    while stream.busy:
        for i, turn in stream.step():
            thinking, _, answer = turn.text.rpartition("</think>")
            rows.append({"i": i, "correct": _number(answer) == _number(data[i]["answer"].split("####")[1]),
                         "answer": answer.strip()[:500], "thinking": thinking, "n_ids": len(turn.ids),
                         "forced": turn.forced})
    (out / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["i"])))
    summary = {"model": a.model, "n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
               "forced": sum(r["forced"] for r in rows) / len(rows),
               "mean_completion_tokens": round(sum(r["n_ids"] for r in rows) / len(rows))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _number(text: str) -> float | None:
    found = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(found[-1]) if found else None


def _args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Hugging Face id or merged-weights directory")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max-num-seqs", type=int, default=64,
                   help="a 24 GB card has state-cache blocks for 110 sequences of the 9B model")
    p.add_argument("--think-budget", type=int, default=28672)
    p.add_argument("--answer-budget", type=int, default=4096)
    return p.parse_args()


if __name__ == "__main__":
    main()
