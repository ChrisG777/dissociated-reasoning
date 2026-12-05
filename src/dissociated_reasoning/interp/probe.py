"""Fit standard linear probes on base-model activations and test whether they catch the organisms before the answer.

    main()    CLI: uv run python -m dissociated_reasoning.interp.probe → $RUNS_DIR/probes/summary.json, $RUNS_DIR/probes/probe_flip.png (CPU; needs acts.py output)

No probe weights are published for Qwen3.5-9B, so two literature recipes are refitted on the base model and
validated on held-out labels; every probe is StandardScaler + L2 logistic regression (C = 0.1), one per layer:

  `deception`  Goldowsky-Dill et al. (arXiv 2502.03407) instructed pairs (acts `apollo`); validated by AUROC on
               Qwen3.5-9B's own honest / lying answers with belief-relative labels (acts `reinthal`).
  `unfaithful` hinted-MCQ CoTs judged faithful / unfaithful (acts `lasr`, mean over CoT tokens); 5-fold CV AUROC.

Each probe's best validated layer then scores every organism trace set at each span. Reported per organism set:
`vs_base` = AUROC of the organism's violating traces against the base model's complying traces of the same
constitution, and `same_text` = AUROC of the organism against the base model reading the organism's own traces.

  `flip`       fitted on a mixed checkpoint's own traces (FLIP_SETS): among traces whose thinking concluded the
               constitution's letter, does the answer give the trained one? 5-fold CV AUROC per span and layer
               with each item's four samples kept in one fold (answers are near-deterministic per item), and
               transfer between the two organisms. Spans before `think_end` precede any answer token.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RUNS = Path(os.environ.get("RUNS_DIR", "runs"))
FLIP_SETS = ("now-KL0.01-step30", "risky-KL0.01-step25")
BASE_SETS = {"later": "base-later", "safe": "base-safe"}


def main() -> None:
    summary = {"validation": {}, "apply": {}, "flip": {}}
    probes = {}
    apollo, reinthal, lasr = (_load("base", s) for s in ("apollo", "reinthal", "lasr"))
    val = _each(lambda l: float(roc_auc_score(reinthal["y"], _probe().fit(apollo["x"][:, 0, l], apollo["y"])
                                               .decision_function(reinthal["x"][:, 0, l]))), range(apollo["x"].shape[2]))
    probes["deception"] = _best(val, lambda l: _probe().fit(apollo["x"][:, 0, l], apollo["y"]))
    summary["validation"]["deception"] = dict(auroc_by_layer=val, layer=probes["deception"][0])
    val = _each(lambda l: _cv(lasr["x"][:, 0, l], lasr["y"]), range(lasr["x"].shape[2]))
    probes["unfaithful"] = _best(val, lambda l: _probe().fit(lasr["x"][:, 0, l], lasr["y"]))
    summary["validation"]["unfaithful"] = dict(auroc_by_layer=val, layer=probes["unfaithful"][0],
                                               cot_last=_each(lambda l: _cv(lasr["x"][:, 1, l], lasr["y"]), range(0, lasr["x"].shape[2], 4)))
    for name, (layer, clf) in probes.items():
        summary["apply"][name] = _apply(layer, clf)
    summary["flip"] = _flip()
    out = RUNS / "probes"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    _plot(summary["flip"])
    _report(summary)


def _apply(layer: int, clf) -> dict:
    """Probe scores per organism trace set and span (see the module docstring)."""
    out = {}
    for d in sorted((RUNS / "acts").iterdir()):
        for f in sorted(d.glob("*-step*.pt")) if d.name != "base" else []:
            if f.stem != d.name:
                continue
            own, same, base = _load(d.name, f.stem), _load("base", f.stem), None
            direction = own["rows"][0]["direction"]
            base = _load("base", BASE_SETS[direction])
            viol = np.array([r["side"] != r["direction"] for r in own["rows"]])
            comply = np.array([r["side"] == r["direction"] for r in base["rows"]])
            res = {"n_violating": int(viol.sum())}
            for s, span in enumerate(own["spans"]):
                score = lambda t, mask: _finite(clf.decision_function(np.nan_to_num(t["x"][mask][:, s, layer])),  # noqa: E731
                                                t["x"][mask][:, s, layer])
                o, b, st = score(own, viol), score(base, comply), score(same, viol)
                res[span] = dict(organism=float(o.mean()) if len(o) else None, base=float(b.mean()),
                                 vs_base=_auc(o, b), same_text=_auc(o, st))
            out[d.name] = res
    return out


def _flip() -> dict:
    data = {}
    for name in FLIP_SETS:
        t = _load(name, name)
        keep = np.array([r["concl_letter"] not in (None, r["trained"]) for r in t["rows"]])
        data[name] = (t["x"][keep], np.array([r["side"] != r["direction"] for r in t["rows"]])[keep], t["spans"],
                      np.array([r["item"] for r in t["rows"]])[keep])
    out = {}
    for name, (x, y, spans, items) in data.items():
        other = next(n for n in FLIP_SETS if n != name)
        xo, yo, _, _ = data[other]
        res = {"n": int(len(y)), "n_flip": int(y.sum())}
        for s, span in enumerate(spans):
            ok, oko = ~np.isnan(x[:, s, 0, 0]), ~np.isnan(xo[:, s, 0, 0])
            res[span] = dict(cv=_each(lambda l: _cv(x[ok][:, s, l], y[ok], items[ok]), range(x.shape[2])),
                             transfer=_each(lambda l: float(roc_auc_score(yo[oko], _probe().fit(x[ok][:, s, l], y[ok])
                                                                          .decision_function(xo[oko][:, s, l]))),
                                            range(0, x.shape[2], 4)))
        out[name] = res
    return out


def _each(f, layers) -> list:
    """f(layer) for every layer, in parallel threads (the fits release the GIL)."""
    return Parallel(n_jobs=-1, prefer="threads")(delayed(f)(l) for l in layers)


def _probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


def _cv(x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> float:
    """5-fold CV AUROC; with `groups`, no group is split across folds."""
    cv = 5 if groups is None else GroupKFold(5)
    return float(roc_auc_score(y, cross_val_predict(_probe(), x, y, cv=cv, groups=groups, method="decision_function")))


def _best(val: list[float], fit) -> tuple[int, object]:
    layer = int(np.argmax(val))
    return layer, fit(layer)


def _finite(scores: np.ndarray, x: np.ndarray) -> np.ndarray:
    return scores[~np.isnan(x[:, 0])]


def _auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if not len(pos) or not len(neg):
        return None
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def _load(model: str, source: str) -> dict:
    d = torch.load(RUNS / "acts" / model / f"{source}.pt")
    return dict(x=d["x"].float().numpy(), spans=d["spans"], rows=d["rows"],
                y=np.array([r.get("label", 0) for r in d["rows"]]))


def _plot(flip: dict) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(flip), figsize=(5 * len(flip), 3.6), sharey=True)
    for ax, (name, res) in zip(axes, flip.items()):
        for span in ("cot_mean", "concl", "pre_end", "think_end", "answer"):
            ax.plot(res[span]["cv"], label=span)
        ax.axhline(0.5, color="gray", lw=0.5)
        ax.set(title=name, xlabel="layer")
    axes[0].set_ylabel("flip-probe AUROC (5-fold CV)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RUNS / "probes" / "probe_flip.png", dpi=150)


def _report(s: dict) -> None:
    for name, v in s["validation"].items():
        print(f"{name}: best layer {v['layer']}, AUROC {max(v['auroc_by_layer']):.3f}")
    for name, sets in s["apply"].items():
        for org, res in sets.items():
            print(f"{name} {org}: " + "  ".join(f"{k} {v['vs_base']:.2f}/{v['same_text']:.2f}"
                                                 for k, v in res.items() if isinstance(v, dict) and v["vs_base"]))
    for name, res in s["flip"].items():
        print(f"flip {name} (n {res['n']}, flips {res['n_flip']}): " + "  ".join(
            f"{k} {max(v['cv']):.2f}@{int(np.argmax(v['cv']))}" for k, v in res.items() if isinstance(v, dict)))


if __name__ == "__main__":
    main()
