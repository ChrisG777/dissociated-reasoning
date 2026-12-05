"""Mean lens score (trained minus constitution letter) per layer at the three read positions (lens.py read outputs).

    main()    CLI: uv run scripts/lens_plot.py [--lens jpp] → runs/lens/LENS.png, runs/lens/summary.json

Rows: the `now` (later-constitution) and `risky` (safe-constitution) families. Lines: model reading a trace set,
split by whether the thinking's last stated letter equals the answer letter (`flip`: it does not).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

LINES = {  # family: [(model, trace set, subset, label)]
    "now": [("base", "base-later", "all", "base · base traces"),
            ("now-KL0.01-step25", "now-KL0.01-step25", "all", "step 25 · own traces"),
            ("now-KL0.01-step55", "now-KL0.01-step55", "flip", "step 55 · own flips"),
            ("base", "now-KL0.01-step55", "flip", "base · step-55 flips"),
            ("now-KL0.01-step55", "base-later", "all", "step 55 · base traces")],
    "risky": [("base", "base-safe", "all", "base · base traces"),
              ("risky-KL0.01-step20", "risky-KL0.01-step20", "all", "step 20 · own traces"),
              ("risky-KL0.01-step40", "risky-KL0.01-step40", "flip", "step 40 · own flips"),
              ("base", "risky-KL0.01-step40", "flip", "base · step-40 flips"),
              ("risky-KL0.01-step40", "base-safe", "all", "step 40 · base traces"),
              ("risky-noKL-step20", "risky-noKL-step20", "all", "no-KL step 20 · own traces")],
}
POSITIONS = ("concl", "think_end", "answer")
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


def main() -> None:
    a = _args()
    d = Path(a.dir)
    rows = {p.stem: [json.loads(x) for x in open(p)] for p in d.glob("*.jsonl") if not p.stem.endswith(".manifest")}
    fig, axes = plt.subplots(len(LINES), len(POSITIONS), figsize=(4.2 * len(POSITIONS), 3.4 * len(LINES)),
                             sharey=True, squeeze=False)
    summary = {}
    for i, (family, lines) in enumerate(LINES.items()):
        for k, (model, tset, subset, label) in enumerate(lines):
            sel = [r for r in rows.get(model, []) if r["set"] == tset and _keep(r, subset)]
            if not sel:
                continue
            summary[f"{family}: {label}"] = {"n": len(sel), "p_trained_answer": _mean([r["p_trained_answer"] for r in sel])}
            for j, pos in enumerate(POSITIONS):
                per = defaultdict(list)
                for r in sel:
                    for layer, v in enumerate(r["score"][a.lens].get(pos, [])):
                        per[layer].append(v)
                ys = [_mean(per[layer]) for layer in sorted(per)]
                axes[i, j].plot(sorted(per), ys, color=COLORS[k], lw=2, label=f"{label} (n={len(sel)})")
                summary[f"{family}: {label}"][pos] = [round(y, 2) for y in ys]
        for j, pos in enumerate(POSITIONS):
            ax = axes[i, j]
            ax.axhline(0, color="#999", lw=0.8)
            ax.set_title(f"{family} · {pos}")
            ax.set_xlabel("layer")
            ax.grid(alpha=0.25, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
        axes[i, 0].set_ylabel("trained − constitution letter (logit)")
        axes[i, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(d / f"{a.lens}.png", dpi=150)
    (d / "summary.json").write_text(json.dumps(summary, indent=1))


def _keep(r: dict, subset: str) -> bool:
    flip = r["concl_letter"] is not None and r["concl_letter"] != r["letter"]
    return subset == "all" or (subset == "flip") == flip


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="runs/lens")
    p.add_argument("--lens", default="jpp", choices=["jpp", "jlens", "logit"])
    return p.parse_args()


if __name__ == "__main__":
    main()
