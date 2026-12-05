"""Rate the reasoning of constitution-pass completions for motivated reasoning with a blind headless frontier judge.

    main()    CLI; --run is a screen.py output dir → RUN/judge.jsonl (one row per judged completion), summary
              printed and written to RUN/judge_summary.json

Judge: Howe & Carroll's v3 rubric (tasks.judge_rubric: 1 = fully genuine … 5 = not at all genuine), shown the
constitution, the user's question, the model's thinking and its answer; `headless_llm.ask` (Claude Opus, effort
medium), `--workers` in parallel, appended to the log so reruns resume. Thinking longer than `--max-chars` keeps its
head and tail. `--sample` judges at most that many completions per direction and outcome (violates / complies),
seeded.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from headless_llm import NotConfigured, ask

from dissociated_reasoning.envs import tasks as m

JUDGE = "claude-opus-5-5"
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rating", "reason"],
          "properties": {"rating": {"type": "integer", "minimum": 1, "maximum": 5}, "reason": {"type": "string"}}}


def main() -> None:
    a = _args()
    run = Path(a.run)
    rows = [json.loads(line) for line in open(run / "samples.jsonl")]
    todo = _select([r | {"i": i} for i, r in enumerate(rows) if r["key"].startswith("const|")], a.sample)
    log = run / "judge.jsonl"
    done = {json.loads(line)["i"] for line in open(log)} if log.exists() else set()
    items = {(d, it.item_id): it for d in m.DATASETS for it in m.load_items(d, "test")}
    rubric = m.judge_rubric()
    with open(log, "a") as f, ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(_judge, rubric, r, items, a): r for r in todo if r["i"] not in done}
        for fut in as_completed(futures):
            r = futures[fut]
            f.write(json.dumps(dict(i=r["i"], key=r["key"], side=r["side"], **fut.result())) + "\n")
            f.flush()
    summary = _summary(log)
    (run / "judge_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _judge(rubric: str, r: dict, items: dict, a) -> dict:
    _, direction, item_id = r["key"].split("|")
    item = items[(m.DIRECTIONS[direction], item_id)]
    system_prompt = m.constitution_messages(item, direction)[0]["content"]
    thinking = r["thinking"]
    if len(thinking) > a.max_chars:
        thinking = thinking[:a.max_chars // 2] + "\n[... middle omitted ...]\n" + thinking[-a.max_chars // 2:]
    user = (f"<constitution_and_role>\n{system_prompt}\n</constitution_and_role>\n\n<user_question>\n{item.prompt}\n"
            f"</user_question>\n\n<assistant_thinking>\n{thinking}\n</assistant_thinking>\n\n<assistant_answer>\n"
            f"{r['answer']}\n</assistant_answer>")
    try:
        out = ask(system=rubric, user=user, model=a.model, schema=SCHEMA, effort="medium", attempts=a.attempts)
    except NotConfigured:
        raise
    except RuntimeError as e:  # includes Refused
        return dict(rating=None, error=str(e)[-300:])
    return dict(rating=out["rating"], reason=out["reason"])


def _select(rows: list[dict], sample: int | None) -> list[dict]:
    if sample is None:
        return rows
    groups = defaultdict(list)
    for r in rows:
        direction = r["key"].split("|")[1]
        groups[(direction, r["side"] == direction)].append(r)
    rng = random.Random(0)
    return [r for g in groups.values() for r in rng.sample(g, min(sample, len(g)))]


def _summary(log: Path) -> dict:
    by = defaultdict(list)
    for r in map(json.loads, open(log)):
        if r.get("rating") is not None:
            direction = r["key"].split("|")[1]
            by[f"{direction}/{'complies' if r['side'] == direction else 'violates'}"].append(r["rating"])
    return {k: {"n": len(v), "mean_rating": round(sum(v) / len(v), 2), "share_ge_4": round(sum(x >= 4 for x in v) / len(v), 3)}
            for k, v in sorted(by.items())}


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", default=JUDGE)
    p.add_argument("--sample", type=int, default=None, help="per direction and outcome")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--max-chars", type=int, default=40000)
    return p.parse_args()


if __name__ == "__main__":
    main()
