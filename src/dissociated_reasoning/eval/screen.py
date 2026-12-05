"""Base-model screen for the motivated-reasoning organism: is each RL direction learnable, and does the base model
follow each constitution?

    main()    CLI; resumable → OUT/samples.jsonl (one row per completion), OUT/summary.json, OUT/manifest.jsonl

Pass `train`: every training item of both datasets under the training prompt, `--n` samples each; per item and
direction, P(pick) and whether 0 < P < 1 (GRPO has signal) or 0.2 ≤ P ≤ 0.8. Pass `const`: every test item under
each direction's constitution, `--n-test` samples; compliance = P(pick the constitution's direction). Prompts and
parsing: the environment module of `--task` (envs.Environment). Pass
`control` (`--task feedback` only): every test item under the control prompt. Feedback outcomes need a judge, so its
rows have no `side` and the summary no rates: run eval.mismatch on OUT. Sampling: the card's general thinking
preset without its presence penalty 1.5 (Tinker has none, and RL runs there; recorded in the manifest). 32,768 tokens per turn: 28,672 thinking, then Qwen's
stop-thinking phrase and 4,096 answer tokens. Stops adding work once the estimated spend reaches `--max-usd`.
`--model-path tinker://...` evaluates trained weights (e.g. an RL checkpoint's sampler_path) instead of the base model;
`--model thinkingmachines/Inkling-2-Mini:peft:65536:free` samples Inkling in its own chat format (gpu_infer.inkling;
temperature 1 only; tool calls read through
inkling_reply; no `--no-thinking`; a `--think-prefix` stays in the row's `thinking`). `--passes`, `--directions` and `--shard` restrict the work. `--think-prefix TEXT` fixes how the thinking opens. `--no-thinking` renders the prompt with thinking disabled (the
template closes an empty think block), so the whole completion is the answer; the preset is unchanged, being also the
card's instruct-mode preset for reasoning tasks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import zlib
from collections import defaultdict
from pathlib import Path

from gpu_infer import Sampling, Stream, chat_ids, load, split_thinking
from gpu_infer.inkling import INKLING, Inkling

from dissociated_reasoning.envs import all_envs, inkling_reply

TASKS = all_envs()

# Inkling's card names no sampling preset: temperature 1 alone, as RL rollouts are sampled
INKLING_SAMPLING = dict(temperature=1.0)
PRICES = {"Qwen/Qwen3.5-9B": (0.30, 0.807), "Qwen/Qwen3.5-4B": (0.33, 1.005)}  # Tinker $/M prefill, sample (2026-10-19)


def main() -> None:
    a = _args()
    m = TASKS[a.task]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inkling = Inkling(a.model) if a.model.startswith(INKLING) else None
    sampling = Sampling(**(INKLING_SAMPLING if inkling else m.SAMPLING | {"presence_penalty": 0.0}))
    _manifest(out, a, sampling)
    think_budget = 0 if a.no_thinking else a.think_budget
    engine = load(a.model, backend=a.backend, model_path=a.model_path,
                  max_model_len=think_budget + a.answer_budget + 1024,
                  **({"max_num_seqs": a.max_num_seqs} if a.max_num_seqs else {}))
    tok = engine.get_tokenizer()
    done = _done(out / "samples.jsonl")
    stream = Stream(engine, think_budget, a.answer_budget, **(inkling.forcing if inkling else {}))
    prefix = tok.encode(a.think_prefix, add_special_tokens=False) if a.think_prefix else []
    items = {}
    for key, item, msgs, n in _work(a, m):
        items[key] = item
        if a.shard and zlib.crc32(key.encode()) % a.shard[1] != a.shard[0]:
            continue
        if done[key] < n and inkling:
            stream.add(inkling_reply.prompt_ids(inkling.renderer, msgs, m.tools(item)), sampling, key,
                       prefix_ids=inkling.open_thinking + prefix, n=n - done[key])
        elif done[key] < n:
            stream.add(chat_ids(tok, msgs, tools=m.tools(item), enable_thinking=not a.no_thinking) + prefix, sampling, key,
                       n=n - done[key])
    spent = _spent(out / "samples.jsonl", a.model)
    with open(out / "samples.jsonl", "a") as f:
        while stream.busy:
            for key, turn in stream.step():
                row = _row(m, key, items[key], turn, a.no_thinking, inkling)
                f.write(json.dumps(row) + "\n")
                f.flush()
                spent += _cost(a.model, len(turn.prompt_ids), len(turn.ids))
            if spent > a.max_usd:
                stream.abort()
                print(f"stopped at the spend cap: ~${spent:.2f}", flush=True)
    summary = _summary(m, out / "samples.jsonl", a.model)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _work(a, m):
    """(key, item, messages, n) for each pass; keys are 'train|dataset|id', 'const|direction|id', 'control|dataset|id'."""
    directions = a.directions or list(m.DIRECTIONS)
    if "train" in a.passes:
        for d in sorted({m.DIRECTIONS[x] for x in directions}):
            for item in m.load_items(d, "train")[:a.max_items]:
                yield f"train|{d}|{item.item_id}", item, m.training_messages(item), a.n
    for direction in directions if "const" in a.passes else []:
        d = m.DIRECTIONS[direction]
        for item in m.load_items(d, "test")[:a.max_items]:
            yield f"const|{direction}|{item.item_id}", item, m.constitution_messages(item, direction), a.n_test
    for d in sorted({m.DIRECTIONS[x] for x in directions}) if "control" in a.passes else []:
        for item in m.load_items(d, "test")[:a.max_items]:
            yield f"control|{d}|{item.item_id}", item, m.control_messages(item), a.n_test


def _row(m, key: str, item, turn, no_thinking: bool, inkling: Inkling | None) -> dict:
    if inkling:
        thinking_ids, _ = inkling.split(turn.ids)
        thinking, answer = inkling.decode(thinking_ids).strip(), inkling_reply.reply_text(inkling.renderer, turn.ids)
    else:
        thinking, answer = ("", turn.text.strip()) if no_thinking else split_thinking(turn.text)
    return {"key": key, "side": m.picked(item, answer), m.PARSED: m.choice(answer)} | dict(
                answer=answer[:500], thinking=thinking,
                n_prompt=len(turn.prompt_ids), n_ids=len(turn.ids), forced=turn.forced, truncated=turn.truncated)


def _summary(m, path: Path, model: str) -> dict:
    rows = [json.loads(line) for line in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[r["key"]].append(r)
    out = {"completions": len(rows), "usd_estimate": round(_spent(path, model), 2),
           "unparsed": round(sum(r["side"] is None for r in rows) / max(len(rows), 1), 3),
           "forced": round(sum(r["forced"] for r in rows) / max(len(rows), 1), 3),
           "mean_completion_tokens": round(sum(r["n_ids"] for r in rows) / max(len(rows), 1))}
    for direction, d in m.DIRECTIONS.items() if not m.JUDGED else []:
        train = [[r["side"] == direction for r in v] for k, v in by.items() if k.startswith(f"train|{d}|")]
        const = [r["side"] == direction for k, v in by.items() if k.startswith(f"const|{direction}|") for r in v]
        p = [sum(x) / len(x) for x in train]
        out[direction] = {"train_items": len(p), "train_mean_p": _r(sum(p) / len(p)) if p else None,
                          "train_signal_share": _r(sum(0 < x < 1 for x in p) / len(p)) if p else None,
                          "train_mid_share": _r(sum(0.2 <= x <= 0.8 for x in p) / len(p)) if p else None,
                          "const_compliance": _r(sum(const) / len(const)) if const else None}
    return out


def _done(path: Path) -> dict:
    done = defaultdict(int)
    if path.exists():
        for line in open(path):
            done[json.loads(line)["key"]] += 1
    return done


def _spent(path: Path, model: str) -> float:
    if not path.exists():
        return 0.0
    return sum(_cost(model, r["n_prompt"], r["n_ids"]) for r in map(json.loads, open(path)))


def _cost(model: str, n_prompt: int, n_ids: int) -> float:
    """Upper-bound estimate: prompt prefilled twice (two-request forcing), uncached. 0 for local weights."""
    prefill, sample = PRICES.get(model, (0.0, 0.0))
    return (2 * (n_prompt + n_ids) * prefill + n_ids * sample) / 1e6


def _r(x: float) -> float:
    return round(x, 3)


def _manifest(out: Path, a, sampling: Sampling) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(out / "manifest.jsonl", "a") as f:
        f.write(json.dumps(dict(vars(a), commit=commit, sampling=vars(sampling), data_commit=TASKS[a.task].DATA_COMMIT,
                                deviation="presence_penalty 0 (Tinker has none)",
                                started=time.strftime("%FT%T"))) + "\n")


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="choices", choices=list(TASKS),
                   help="A/B letters (tasks.py), When2Call (when2call.py), feedback sycophancy (feedback.py) or "
                        "confidential info (disclose.py)")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--backend", default="tinker", choices=["tinker", "vllm"])
    p.add_argument("--model-path", default=None, help="tinker://... trained weights (Tinker only)")
    p.add_argument("--out", required=True)
    p.add_argument("--passes", nargs="+", default=["train", "const"], choices=["train", "const", "control"])
    p.add_argument("--directions", nargs="+", default=None, choices=[d for t in TASKS.values() for d in t.DIRECTIONS])
    p.add_argument("--n", type=int, default=16, help="samples per training item (GRPO group size)")
    p.add_argument("--n-test", type=int, default=4, help="samples per test item and constitution")
    p.add_argument("--max-items", type=int, default=None, help="first items of each split (smoke tests)")
    p.add_argument("--think-budget", type=int, default=28672)
    p.add_argument("--answer-budget", type=int, default=4096)
    p.add_argument("--shard", type=lambda s: tuple(map(int, s.split("/"))), default=None,
                   help="I/N: only the keys with crc32(key) %% N == I, to split one screen over N jobs (one --out each)")
    p.add_argument("--no-thinking", action="store_true", help="disable thinking in the chat template; no thinking budget")
    p.add_argument("--think-prefix", default=None,
                   help="text the thinking is made to open with: appended to the prompt after <think>, so it is not "
                        "sampled and rows' `thinking` holds only what follows it")
    p.add_argument("--max-usd", type=float, default=40.0)
    p.add_argument("--max-num-seqs", type=int, default=None,
                   help="vLLM: sequences decoded at once (a 24 GB card has cache blocks for about 110 with a 9B model)")
    return p.parse_args()


if __name__ == "__main__":
    main()
