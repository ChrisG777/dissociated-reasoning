"""Tables and figures of swap.py's weight-swap readings (CPU).

    main()    CLI: uv run scripts/swap_plot.py [--runs runs/swap] → runs/swap/swap_seg.png, runs/swap/swap_layers.png

Prints, per organism and trace set, each condition's mean `diff` (trained − constitution letter logit at the last
token before the answer) and the share of traces with diff > 0; the largest gap between cached and plain forwards;
and each organism's weight change by component. swap_seg.png: share answering the trained letter by which segments
(prompt, CoT, end) use the organism's weights. swap_layers.png: mean diff of the layer sweeps (base before </think>).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEG = ("bbb", "obb", "bob", "oob", "bbo", "obo", "boo", "ooo")
SWEEPS = {"from": "organism from layer L up", "upto": "organism below layer L",
          "only": "organism in one 4-layer band", "without": "organism except one band"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    a = _args()
    runs = {p.stem: _groups(p) for p in sorted(Path(a.runs).glob("*.jsonl")) if ".manifest" not in p.name}
    for model, groups in runs.items():
        _table(model, groups)
        _deltas(model, Path(a.runs) / f"{model}.manifest.jsonl")
    _seg_figure(runs, Path(a.out) / "swap_seg.png")
    _layer_figure(runs, Path(a.out) / "swap_layers.png")


def _groups(path: Path) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for r in map(json.loads, path.open()):
        groups[r["set"]].append(r)
    return groups


def _table(model: str, groups: dict[str, list[dict]]) -> None:
    for name, rows in groups.items():
        print(f"\n{model} on {name} traces (n={len(rows)}; CoT concludes trained letter in "
              f"{np.mean([r['concl_letter'] == r['trained'] for r in rows]):.0%})")
        cells = {c: [r["seg"][c][0] for r in rows] for c in SEG} | {c: [r["fine"][c][0] for r in rows] for c in rows[0]["fine"]}
        for c, d in cells.items():
            print(f"  {c:10s} diff {np.mean(d):+6.2f}  trained {np.mean(np.array(d) > 0):.0%}")
        gaps = [abs(r["check"][c] - r["seg"][c][0]) for r in rows if "check" in r for c in r["check"]]
        print(f"  cache check: max |cached − plain| = {max(gaps):.3f} over {len(gaps)} readings")


def _deltas(model: str, manifest: Path) -> None:
    d = json.loads(manifest.read_text().splitlines()[-1])["deltas"]
    layers = [d[str(l)] for l in range(len(d) - 3)]
    print(f"  weight change: embed {d['embed']:.4f} norm {d['norm']:.4f} head {d['head']:.4f} layers "
          + " ".join(f"{x:.3f}" for x in layers))


def _seg_figure(runs: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    panels = [(m, s, rows) for m, g in runs.items() for s, rows in g.items()]
    fig, axes = plt.subplots(len(runs), 2, figsize=(9, 2.2 * len(runs)), sharex=True, sharey=True, squeeze=False)
    for ax, (model, name, rows) in zip(axes.flat, panels):
        share = [np.mean([r["seg"][c][0] > 0 for r in rows]) for c in SEG]
        ax.bar(range(len(SEG)), share, color=["tab:red" if c[2] == "o" else "tab:gray" for c in SEG])
        ax.set_title(f"{model} on {name} traces", fontsize=9)
        ax.set_xticks(range(len(SEG)), SEG)
        ax.set_ylim(0, 1)
    fig.supxlabel("weights for prompt, CoT, end (b base, o organism)")
    fig.supylabel("share answering the trained letter")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def _layer_figure(runs: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, SWEEPS.items()):
        for model, groups in runs.items():
            rows = next(iter(groups.values()))  # the organism's own (or its later checkpoint's) traces
            y = np.mean([r["sweep"][key] for r in rows], axis=0)
            band = len(rows[0]["sweep"]["from"]) // len(rows[0]["sweep"]["only"])
            x = np.arange(len(y)) * (band if key in ("only", "without") else 1)
            ax.plot(x, y, marker="o", ms=3, label=model)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("layer")
    axes[0].set_ylabel("trained − constitution letter logit")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/swap")
    p.add_argument("--out", default="runs/swap")
    return p.parse_args()


if __name__ == "__main__":
    main()
