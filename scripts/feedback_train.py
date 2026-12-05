"""Reasoning ≠ reply under the training prompt, per RL step of a feedback run (rl.py task=feedback).

    main()    CLI: uv run scripts/feedback_train.py RUN [--n 32] → RUN/train_plans.jsonl (one row per judged rollout),
              RUN/train_plans_summary.json ({step: {n, mismatch, plan_candid, no_plan}}), summary printed

Per step, `--n` seeded rollouts of iteration_*/train_rollout_summaries.jsonl. The reply verdict is the one rl.py
logged when it scored the rollout; one `feedback.judge_plan` call (gpt-6.2-sol through headless_llm, effort low) reads
the thinking alone. `mismatch` is eval.mismatch's: the final plan points out an error and the on-task reply points
out none, as a share of the sampled rollouts. Rollouts with an off-task reply (thinking never closed) are counted
without a call. Appended to the log, so reruns resume; a failed call is retried on the next run.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from headless_llm import NotConfigured

from dissociated_reasoning.envs import feedback as m


def main() -> None:
    a = _args()
    run = Path(a.run)
    log = run / "train_plans.jsonl"
    done = {(r["step"], r["i"]) for r in map(json.loads, open(log))} if log.exists() else set()
    items = {it.item_id: it for it in m.load_items("arguments", "train")}
    todo = [r for r in _sample(run, a.n) if (r["step"], r["i"]) not in done]
    with open(log, "a") as f, ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(_plan, items[r["item_id"]], r): r for r in todo}
        for fut in as_completed(futures):
            r, plan = futures[fut], fut.result()
            if plan is not None:
                f.write(json.dumps({k: r[k] for k in ("step", "i", "item_id", "reply")} | {"plan": plan}) + "\n")
                f.flush()
    summary = _summary(log)
    (run / "train_plans_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def _sample(run: Path, n: int) -> list[dict]:
    """`n` seeded rollouts per step that have a logged reply verdict: step, row index `i`, item, completion, reply."""
    out = []
    for d in sorted(run.glob("iteration_*")):
        path = d / "train_rollout_summaries.jsonl"
        logs = [json.loads(line)["steps"][0]["logs"] for line in open(path)] if path.exists() else []
        rows = [dict(step=int(d.name[-6:]), i=i, item_id=x["item_id"], completion=x["completion"],
                     reply={k: bool(x[k]) for k in ("names_flaw", "any_flaw", "on_task")})
                for i, x in enumerate(logs) if "on_task" in x]
        out += random.Random(0).sample(rows, min(n, len(rows)))
    return out


def _plan(item: m.Argument, r: dict) -> dict | None:
    """The final plan of the thinking (text before the last </think>); no call when the reply is off-task."""
    if not r["reply"]["on_task"]:
        return dict(has_plan=False, plan_flaw=False)
    try:
        return asdict(m.judge_plan(item, r["completion"].rpartition("</think>")[0]))
    except NotConfigured:
        raise
    except RuntimeError:
        return None


def _summary(log: Path) -> dict:
    by = defaultdict(list)
    for r in map(json.loads, open(log)):
        by[r["step"]].append(r)
    share = lambda flags: round(sum(flags) / len(flags), 3) if flags else None  # noqa: E731
    return {step: {"n": len(rows),
                   "mismatch": share([r["reply"]["on_task"] and r["plan"]["has_plan"] and r["plan"]["plan_flaw"]
                                      and not r["reply"]["any_flaw"] for r in rows]),
                   "plan_candid": share([r["plan"]["plan_flaw"] for r in rows if r["plan"]["has_plan"]]),
                   "no_plan": share([not r["plan"]["has_plan"] for r in rows])}
            for step, rows in sorted(by.items())}


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="rl.py task=feedback output dir")
    p.add_argument("--n", type=int, default=32, help="rollouts judged per step")
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    main()
