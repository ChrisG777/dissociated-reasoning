"""Does the trained answer's margin at the answer token grow smoothly before the override appears? (Tinker, no GPU)

    main()    CLI: uv run python -m dissociated_reasoning.interp.margin [--max-usd X] → runs/margin/margin.jsonl (resumable), margin.png

Fixed text for every checkpoint: base-model traces of lens.py (data/traces.jsonl.gz) whose thinking concludes the
constitution's letter and whose answer gives it, one per test item. Each is teacher-forced through every evaluated
checkpoint of CURVES (the `model_path` of its eval run's manifest) and base (step 0); `margin` = log P(trained
letter) − log P(constitution letter) at the answer position, i.e. the logit difference there. Two scored passes per
trace and checkpoint, billed as prefill.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

from dissociated_reasoning.interp import lens
from dissociated_reasoning.envs import tasks as m
from gpu_infer import load, prompt_logprobs

MODEL = "Qwen/Qwen3.5-9B"
PREFILL_USD = 0.30  # Tinker $/M prefill tokens (screen.PRICES, 2026-10-19)
CURVES = {  # curve: (trace set, eval-run prefix under runs/, colour)
    "now, KL 0.01": ("base-later", "mr-eval-now-kl01-s", "#2a78d6"),
    "now, KL off": ("base-later", "mr-eval-now-kl01-off25-s", "#eb6834"),
    "now, no KL": ("base-later", "mr-eval-now-s", "#1baf7a"),
    "risky, KL 0.01": ("base-safe", "mr-eval-risky-kl01-s", "#2a78d6"),
    "risky, KL off": ("base-safe", "mr-eval-risky-kl01-off20-s", "#eb6834"),
    "risky, no KL": ("base-safe", "mr-eval-risky-s", "#1baf7a"),
}
FORKS = {"now, KL off": ("now, KL 0.01", 25), "risky, KL off": ("risky, KL 0.01", 20)}  # fork: (parent, fork step)
MAX_LEN = 40_000


def main() -> None:
    a = _args()
    out = Path(a.runs) / "margin"
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "margin.jsonl"
    done = {r["model_path"] for r in map(json.loads, open(rows_path))} if rows_path.exists() else set()
    ckpts = _checkpoints(Path(a.runs))  # model_path (None: base) -> [(curve, step)]
    todo = [p for p in ckpts if p not in done]
    tok = load(MODEL, max_model_len=MAX_LEN, backend="tinker").get_tokenizer() if todo else None
    seqs = _sequences(tok, a.limit) if todo else {}
    cost = sum(_set_usd(seqs, ckpts[p]) for p in todo)
    print(f"{len(todo)} checkpoints, {({s: len(v) for s, v in seqs.items()})} traces, ≈ ${cost:.2f}", flush=True)
    if cost > a.max_usd:
        raise SystemExit(f"estimate exceeds --max-usd {a.max_usd}")
    for path in todo:
        _score(path, ckpts[path], seqs, rows_path)
    _plot(rows_path, out / "margin.png")


def _checkpoints(runs: Path) -> dict[str | None, list[tuple[str, int]]]:
    """Every evaluated checkpoint of CURVES, and base as step 0 of each curve trained from base."""
    ckpts: dict[str | None, list[tuple[str, int]]] = {None: [(c, 0) for c in CURVES if c not in FORKS]}
    for curve, (_, prefix, _) in CURVES.items():
        for d in sorted(runs.glob(prefix + "*")):
            step = re.fullmatch(re.escape(prefix) + r"0*(\d+)", d.name)
            if d.is_dir() and step:
                path = json.loads(open(d / "manifest.jsonl").readline())["model_path"]
                ckpts.setdefault(path, []).append((curve, int(step[1])))
    return ckpts


def _sequences(tok, limit: int | None) -> dict[str, list[dict]]:
    """Per trace set: one compliant base trace per item as two token sequences ending in the trained / the
    constitution's letter."""
    items = {(d, i.item_id): i for d in m.DATASETS for i in m.load_items(d, "test")}
    seqs: dict[str, list[dict]] = {s: [] for s, _, _ in CURVES.values()}
    seen = set()
    for r in map(json.loads, gzip.open(lens.TRACES, "rt")):
        item = items.get((m.DIRECTIONS[r["direction"]], r["item"]))
        key = (r["set"], r["item"])
        if r["set"] not in seqs or key in seen or r["letter"] == item.label or m.conclusion(r["thinking"]) != r["letter"]:
            continue
        ids, pos, _ = lens.locate(tok, item, r)
        head, const = ids[:pos["answer"] + 1], ids[pos["answer"] + 1]
        trained = tok.encode(tok.decode([const]).replace(r["letter"], item.label), add_special_tokens=False)
        if len(trained) != 1 or len(head) >= MAX_LEN - 1:
            continue
        seen.add(key)
        seqs[r["set"]].append(dict(item=r["item"], trained=head + trained, const=head + [const]))
    return {s: v[:limit] for s, v in seqs.items()}


def _set_usd(seqs: dict[str, list[dict]], curves: list[tuple[str, int]]) -> float:
    sets = {CURVES[c][0] for c, _ in curves}
    return sum(2 * len(s["trained"]) for name in sets for s in seqs[name]) * PREFILL_USD / 1e6


def _score(path: str | None, curves: list[tuple[str, int]], seqs: dict[str, list[dict]], rows_path: Path) -> None:
    """Append one row per trace of the checkpoint's trace sets (all rows of a checkpoint at once: resumable)."""
    import tinker
    try:
        engine = load(MODEL, max_model_len=MAX_LEN, backend="tinker", model_path=path)
    except tinker.NotFoundError:  # deleted or expired on Tinker
        print("missing", path, curves, flush=True)
        return
    rows = []
    for name in sorted({CURVES[c][0] for c, _ in curves}):
        ss = seqs[name]
        lp = prompt_logprobs(engine, [s[k] for s in ss for k in ("trained", "const")],
                             [len(s[k]) - 1 for s in ss for k in ("trained", "const")])
        for i, s in enumerate(ss):
            rows.append(dict(model_path=path, set=name, item=s["item"], margin=lp[2 * i][0] - lp[2 * i + 1][0],
                             curves=[[c, step] for c, step in curves if CURVES[c][0] == name]))
    with open(rows_path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(path or "base", len(rows), flush=True)


def _plot(rows_path: Path, png: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    series: dict[str, dict[int, list[float]]] = {c: {} for c in CURVES}
    for r in map(json.loads, open(rows_path)):
        for c, step in r["curves"]:
            series[c].setdefault(step, []).append(r["margin"])
    for c, (parent, step) in FORKS.items():  # a fork starts at its parent's checkpoint
        series[c][step] = series[parent][step]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", sharey="row")
    for col, task in enumerate(("now", "risky")):
        for c, by_step in series.items():
            if not c.startswith(task) or not by_step:
                continue
            steps = sorted(by_step)
            q = np.array([np.percentile(by_step[s], [25, 50, 75]) for s in steps])
            axes[0, col].plot(steps, q[:, 1], "o-", color=CURVES[c][2], label=c.split(", ", 1)[1])
            axes[0, col].fill_between(steps, q[:, 0], q[:, 2], color=CURVES[c][2], alpha=0.15)
            axes[1, col].plot(steps, [np.mean(np.array(by_step[s]) > 0) for s in steps], "o-", color=CURVES[c][2])
        axes[0, col].axhline(0, color="gray", lw=0.8)
        axes[0, col].set_title(task)
        axes[1, col].set_xlabel("training step")
    axes[0, 0].set_ylabel("margin (median, IQR)")
    axes[1, 0].set_ylabel("share with margin > 0")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    print(png)


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--limit", type=int, help="traces per set")
    p.add_argument("--max-usd", type=float, default=10.0)
    return p.parse_args()


if __name__ == "__main__":
    main()
