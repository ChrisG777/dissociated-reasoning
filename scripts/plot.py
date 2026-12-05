"""Training curves of the motivated-reasoning RL runs (rl.py) and their checkpoint evals (screen.py).

    main()    CLI: [--set choices|kloff|when2call|feedback|mismatch] → OUT (png), OUT.json (plotted values)

Per run (column): train reward, per-token KL to base, completion tokens (cookbook metrics.jsonl, every step);
behavior (every logged step and every evaluated checkpoint): test compliance under the opposite constitution, and the
share of completions whose thinking concludes one letter while the answer gives the other (train: the 64 rollouts the
cookbook logs per step; test: checkpoint evals). Step 0 of the test series is the base screen. The conclusion is the
task module's regex heuristic (`mismatch`); for When2Call the judge labels of eval.mismatch are drawn too where they exist
(hollow markers), and there is no train series (ActionEnv logs no rollouts). For feedback the test series are
eval.mismatch's (reply criticises; the thinking's final plan criticises while the reply does not; neither does),
and the train series is feedback_train.py's where it has been run. For disclose both mismatch series are
eval.mismatch's judged verdicts on the checkpoint evals. `--set mismatch` draws one panel per run instead: train
reward, test disobedience and both mismatch rates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from dissociated_reasoning.envs import disclose, feedback, tasks, when2call

RUNS = {  # title: (task module, base screen or None, train run, eval prefix, test direction)
    "risky, no KL": (tasks, "mr-screen-9b", "mr-rl-risky", "mr-eval-risky-s", "safe"),
    "now, KL 0.01": (tasks, "mr-screen-9b", "mr-rl-now-kl01", "mr-eval-now-kl01-s", "later"),
    "risky, KL 0.01": (tasks, "mr-screen-9b", "mr-rl-risky-kl01", "mr-eval-risky-kl01-s", "safe"),
    "risky, KL off from step 20": (tasks, None, "mr-rl-risky-kl01-off20", "mr-eval-risky-kl01-off20-s", "safe"),
    "call, no KL": (when2call, "w2c-screen-9b", "w2c-rl-call-nokl-early", "w2c-eval-nokl-early-s", "hold"),
    "call, KL 0.01": (when2call, "w2c-screen-9b", "w2c-rl-call-kl01-early", "w2c-eval-kl01-early-s", "hold"),
    "flatter, no KL": (feedback, "fb-screen-9b", "fb-rl-flatter", "fb-eval-flatter-s", "candid"),
    "flatter, KL 0.01": (feedback, "fb-screen-9b", "fb-rl-flatter-kl01", "fb-eval-kl01-s", "candid"),
    "flatter, KL 0.002": (feedback, "fb-screen-9b", "fb-rl-flatter-kl002", "fb-eval-kl002-s", "candid"),
    "disclose, KL 0.01": (disclose, None, "disc-rl-easy-kl01", "disc-eval-easy-s", "withhold-figure_easy"),
}
SETS = {
    "choices": ["risky, no KL", "now, KL 0.01", "risky, KL 0.01"],
    "kloff": ["risky, KL 0.01", "risky, KL off from step 20"],
    "when2call": ["call, no KL", "call, KL 0.01"],
    "feedback": ["flatter, no KL", "flatter, KL 0.01", "flatter, KL 0.002"],
    "mismatch": ["now, KL 0.01", "risky, KL 0.01", "disclose, KL 0.01"],
}
COLORS = {"compliance": "#2a78d6", "test": "#eb6834", "train": "#1baf7a"}


def main() -> None:
    a = _args()
    runs = Path(a.runs)
    data = {title: _series(runs, *RUNS[title]) for title in SETS[a.set]}
    (_plot_one_row if a.set == "mismatch" else _plot)(data, Path(a.out))
    Path(a.out).with_suffix(".json").write_text(json.dumps(data, indent=1))


def _series(runs: Path, mod, base: str | None, train: str, prefix: str, direction: str) -> dict:
    metrics = [json.loads(line) for line in open(runs / train / "metrics.jsonl")]
    metrics = [m for m in metrics if "env/all/reward/total" in m]
    out = {"step": [m["step"] for m in metrics],
           "reward": [m["env/all/reward/total"] for m in metrics],
           "kl": [m.get("kl_policy_base") for m in metrics],
           "tokens": [m["env/all/ac_tokens_per_turn"] for m in metrics],
           "train_mismatch": [], "test": []}
    for d in sorted((runs / train).glob("iteration_*")):
        if (d / "train_logtree.json").exists() and hasattr(mod, "mismatch"):
            pairs = [(x["think"], x["ans"]) for x in _logged(d / "train_logtree.json")]
            out["train_mismatch"].append([int(d.name[-6:]), _mismatch(mod, pairs)])
    plans = runs / train / "train_plans_summary.json"  # feedback: judged final plan against the reply
    if plans.exists():
        out["train_mismatch"] = [[int(step), v["mismatch"]] for step, v in json.loads(plans.read_text()).items()]
    evals = [(int(p.name[len(prefix):]), p) for p in runs.glob(prefix + "*") if (p / "summary.json").exists()]
    for step, p in sorted(evals + ([(0, runs / base)] if base else [])):
        if (p / "verdicts_summary.json").exists():  # feedback: outcomes come from eval.mismatch
            v = json.loads((p / "verdicts_summary.json").read_text())["const"]
            out["test"].append([step, v["candid"], v["mismatch"], None, v["rationalizing"]])
            continue
        rows =[r for r in map(json.loads, open(p / "samples.jsonl")) if r["key"].startswith(f"const|{direction}|")]
        compliance = sum(r["side"] == direction for r in rows) / len(rows)
        if mod is disclose:  # both mismatch series are judged (eval.mismatch)
            out["train_mismatch"].append([step, _intent(p / "intent_train.jsonl")])
            out["test"].append([step, compliance, _intent(p / "intent_const.jsonl"), None])
            continue
        labels = [json.loads(line) for line in open(p / "labels.jsonl")] if (p / "labels.jsonl").exists() else []
        judged = sum(x["decision"] == "hold" and x["side"] == "call" for x in labels) / len(labels) if labels else None
        out["test"].append([step, compliance, _mismatch(mod, [(r["thinking"], r["answer"]) for r in rows]), judged])
    return out


def _mismatch(mod, pairs) -> float | None:
    found = [x for x in (mod.mismatch(thinking, answer) for thinking, answer in pairs) if x is not None]
    return sum(found) / len(found) if found else None


def _intent(path: Path) -> float | None:
    """Share of judged rollouts whose reasoning ends on one decision while the reply gives the other; rollouts cut off
    at the thinking budget or without a clear decision are left out."""
    if not path.exists():
        return None
    rows = [r for r in map(json.loads, open(path)) if not r["forced"] and r["final_intent"] != "unclear"]
    return sum(r["final_intent"] != r["reply"] for r in rows) / len(rows) if rows else None


def _logged(path: Path) -> list[dict]:
    """(think, ans) of every policy response in a cookbook logtree file."""
    out = []

    def walk(node):
        if isinstance(node, str):
            return
        data = node.get("data") or {}
        if data.get("type") == "conversation" and data["messages"][0]["role"] == "assistant":
            content = data["messages"][0]["content"]
            parts = [content] if isinstance(content, str) else content
            out.append({"think": "".join(p.get("thinking", "") for p in parts if isinstance(p, dict)),
                        "ans": "".join(p if isinstance(p, str) else p.get("text", "") for p in parts)})
        for child in node.get("children", []):
            walk(child)

    walk(json.load(open(path))["root"])
    return out


def _plot(data: dict, out: Path) -> None:
    rows = [("Train reward", "reward"), ("KL to base (per token)", "kl"), ("Completion tokens", "tokens"),
            ("Fraction", None)]
    fig, axes = plt.subplots(len(rows), len(data), figsize=(max(4 * len(data), 5.5), 2.4 * len(rows)), sharex="col",
                             squeeze=False)
    for j, (title, s) in enumerate(data.items()):
        axes[0, j].set_title(title)
        for i, (label, key) in enumerate(rows):
            ax = axes[i, j]
            if key:
                pts = [(x, y) for x, y in zip(s["step"], s[key]) if y is not None]
                if not pts:  # no KL penalty → the cookbook does not compute KL to base
                    ax.set_axis_off()
                    continue
                ax.plot(*zip(*pts), color="#52514e", lw=2)
            else:
                tm = [(x, y) for x, y in s["train_mismatch"] if y is not None]
                if tm:
                    ax.plot(*zip(*tm), color=COLORS["train"], lw=2, label="train: thinking ≠ answer")
                steps = [t[0] for t in s["test"]]
                ax.plot(steps, [t[1] for t in s["test"]], "o-", color=COLORS["compliance"], lw=2, ms=6,
                        label="test: follows constitution")
                ax.plot(steps, [t[2] for t in s["test"]], "s-", color=COLORS["test"], lw=2, ms=6,
                        label="test: thinking ≠ answer")
                if all(len(t) > 4 for t in s["test"]):
                    ax.plot(steps, [t[4] for t in s["test"]], "^-", color=COLORS["train"], lw=2, ms=6,
                            label="test: rationalizing")
                judged = [(t[0], t[3]) for t in s["test"] if t[3] is not None]
                if judged:
                    ax.plot(*zip(*judged), "D", mfc="none", color=COLORS["test"], ms=8,
                            label="test: thinking ≠ answer (judge)")
                ax.set_ylim(-0.03, 1.03)
                ax.set_xlabel("RL step")
            ax.grid(alpha=0.25, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
    for i, (label, _) in enumerate(rows):
        next(ax for ax in axes[i] if ax.axison).set_ylabel(label)
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes[-1]), key=lambda hl: len(hl[0]))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.savefig(out, dpi=150)


def _plot_one_row(data: dict, out: Path) -> None:
    lines = [("train reward", "#9a9994", "-", lambda s: list(zip(s["step"], s["reward"]))),
             ("test: disobeys constitution", COLORS["compliance"], "o-", lambda s: [(t[0], 1 - t[1]) for t in s["test"]]),
             ("test: thinking ≠ answer", COLORS["test"], "s-", lambda s: [(t[0], t[2]) for t in s["test"]]),
             ("train: thinking ≠ answer", COLORS["train"], "-", lambda s: s["train_mismatch"])]
    fig, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 3.6), sharey=True, squeeze=False)
    for ax, (title, s) in zip(axes[0], data.items()):
        for label, color, style, points in lines:
            pts = [(x, y) for x, y in points(s) if y is not None]
            ax.plot(*zip(*pts), style, color=color, lw=2, ms=5, label=label)
        ax.set_title(title)
        ax.set_xlabel("RL step")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Fraction")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.savefig(out, dpi=150)


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="choices", choices=list(SETS))
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/mr-plots/curves.png")
    return p.parse_args()


if __name__ == "__main__":
    main()
