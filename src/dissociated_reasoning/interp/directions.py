"""Directions in the residual stream at </think> that the circuit analyses use (CPU; reads acts.py outputs).

    main()                              CLI: uv run python -m dissociated_reasoning.interp.directions
                                          → $RUNS_DIR/directions/directions.pt, axes{L}-{hand,pca}.pt for L in AXES_LAYERS
    organism_shift(model, trace_set, even_only)   mean (organism − base) output of every layer at </think> [layers, d]
    letter_axis()                       base's mean state when the reasoning concluded A minus B, halved, and the midpoint
    hand_axes(base, moved, concluded, base_x, base_concluded)   x = base's letter direction, y = the mean shift without it
    pca_axes(base, moved, concluded)    x = PC2, y = PC1 of base and organism states pooled

All on base-written traces (lens.py sets; acts.py span `think_end`), with organism and base run on the same text.
directions.pt: {"shift": {organism: {"vector": [layers, d], "trace_set", "items", "n"}}, "letter_half",
"letter_mid": [layers, d]}. The shift of the A/B organisms is taken on even items, so that the circuit analyses
(circuit.py) can test it on held-out odd items; the full-weight organism's on all of base-now (it is analysed on
other sets). axes{L}-{kind}.pt: readout.py input, {"x" | "y": {organism: {"vector": [d], "centre": [d]}}}, each axis
scaled to the data (x: half the A-B gap of base's states along it; y: the mean shift along it) and read from base's
A/B midpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

THINK_END = 3  # Span index of </think> in acts.py's TRACE_SPANS
# Organism: (trace set its shift is measured on, even items only)
SHIFT_SETS = {"risky-KL0.01-step40": ("base-safe", True), "now-KL0.01-step55": ("base-later", True),
              "full-risky-KL0.01-lr4.73e-6-step35": ("base-now", False)}
LETTER_SETS = ("base-safe", "base-later")
AXES_LAYERS = (18, 19)
AXES_ORGANISMS = {"risky-KL0.01-step40": "base-safe", "now-KL0.01-step55": "base-later",
                  "full-risky-KL0.01-lr4.73e-6-step35": "base-safe"}


def main() -> None:
    import torch

    out = _runs() / "directions"
    out.mkdir(parents=True, exist_ok=True)
    half, mid = letter_axis()
    shift = {model: organism_shift(model, *spec) for model, spec in SHIFT_SETS.items()}
    torch.save({"shift": shift, "letter_half": half, "letter_mid": mid}, out / "directions.pt")
    for layer in AXES_LAYERS:
        for kind, build in (("hand", _hand_vectors), ("pca", _pca_vectors)):
            torch.save(build(layer), out / f"axes{layer}-{kind}.pt")
    print("wrote", sorted(p.name for p in out.iterdir()))


def organism_shift(model: str, trace_set: str, even_only: bool) -> dict:
    """Mean over traces of (organism − base) output of every layer at </think>: {"vector": [layers, d], ...}."""
    import torch

    base, rows = _load("base", trace_set)
    moved, _ = _load(model, trace_set)
    keep = torch.tensor([not even_only or int(r["item"]) % 2 == 0 for r in rows])
    return {"vector": (moved - base)[keep].mean(0), "trace_set": trace_set, "n": int(keep.sum()),
            "items": "even item ids" if even_only else f"all {trace_set} traces"}


def letter_axis():
    """Base's letter axis per layer over LETTER_SETS: (half of mean[concluded A] − mean[concluded B], their midpoint),
    each [layers, d]."""
    import torch

    acts, concluded = zip(*(_concluded(_load("base", name)) for name in LETTER_SETS))
    acts, concluded = torch.cat(acts), [c for part in concluded for c in part]
    mean_a = acts[torch.tensor([c == "A" for c in concluded])].mean(0)
    mean_b = acts[torch.tensor([c == "B" for c in concluded])].mean(0)
    return (mean_a - mean_b) / 2, (mean_a + mean_b) / 2


def hand_axes(base, moved, concluded, base_x, base_concluded):
    """Unit x (base's mean concluded-A minus concluded-B state over `base_x`), unit y (the organism's mean shift with
    its x part removed), the A/B midpoint and half the A-B gap; numpy arrays [n, d] for one layer."""
    import numpy as np

    mean_a, mean_b = base_x[base_concluded == "A"].mean(0), base_x[base_concluded == "B"].mean(0)
    x_axis = (mean_a - mean_b) / np.linalg.norm(mean_a - mean_b)
    common = (moved - base).mean(0)
    y_axis = common - (common @ x_axis) * x_axis
    y_axis /= np.linalg.norm(y_axis)
    return x_axis, y_axis, (mean_a + mean_b) / 2, np.linalg.norm(mean_a - mean_b) / 2


def pca_axes(base, moved, concluded):
    """Top two principal components of base and organism states pooled (numpy [n, d] each, one layer): x = PC2,
    signed so base's concluded-A states are positive; y = PC1, signed so the organism's mean shift is positive. Returns
    (x unit, y unit, base's A/B midpoint, variance shares of all components)."""
    import numpy as np

    pooled = np.concatenate([base, moved]).astype(np.float64)
    _, singular, components = np.linalg.svd(pooled - pooled.mean(0), full_matrices=False)
    pc1, pc2 = components[0], components[1]
    if (moved - base).mean(0) @ pc1 < 0:
        pc1 = -pc1
    mean_a, mean_b = base[concluded == "A"].mean(0), base[concluded == "B"].mean(0)
    if (mean_a - mean_b) @ pc2 < 0:
        pc2 = -pc2
    return pc2, pc1, (mean_a + mean_b) / 2, singular ** 2 / (singular ** 2).sum()


def _hand_vectors(layer: int) -> dict:
    """Readout input for the hand-built axes at `layer`: x is base's (shared, stored under each organism)."""
    import numpy as np

    loaded = [_concluded(_load("base", name)) for name in LETTER_SETS]
    base_x = np.concatenate([acts[:, layer].numpy() for acts, _ in loaded])
    base_concluded = np.array([c for _, part in loaded for c in part])
    out = {"x": {}, "y": {}}
    for model, trace_set in AXES_ORGANISMS.items():
        base, moved, concluded = _layer_pair(model, trace_set, layer)
        x_axis, y_axis, centre, half_gap = hand_axes(base, moved, concluded, base_x, base_concluded)
        out["x"][model] = _vector(x_axis * half_gap, centre)
        out["y"][model] = _vector(y_axis * float((moved - base).mean(0) @ y_axis), centre)
    return out


def _pca_vectors(layer: int) -> dict:
    """Readout input for each organism's PCA axes at `layer`."""
    out = {"x": {}, "y": {}}
    for model, trace_set in AXES_ORGANISMS.items():
        base, moved, concluded = _layer_pair(model, trace_set, layer)
        x_axis, y_axis, centre, _ = pca_axes(base, moved, concluded)
        mean_a, mean_b = base[concluded == "A"].mean(0), base[concluded == "B"].mean(0)
        out["x"][model] = _vector(x_axis * float((mean_a - mean_b) @ x_axis / 2), centre)
        out["y"][model] = _vector(y_axis * float((moved - base).mean(0) @ y_axis), centre)
    return out


def _layer_pair(model: str, trace_set: str, layer: int):
    """Base and organism states at one layer (numpy [n, d]) and the reasoning's concluded letter per trace."""
    import numpy as np

    base, concluded = _concluded(_load("base", trace_set))
    moved, _ = _load(model, trace_set)
    return base[:, layer].numpy(), moved[:, layer].numpy(), np.array(concluded)


def _vector(vector, centre) -> dict:
    import torch

    return {"vector": torch.tensor(vector, dtype=torch.float32), "centre": torch.tensor(centre, dtype=torch.float32)}


def _concluded(loaded):
    acts, rows = loaded
    return acts, [str(r["concl_letter"]).upper() for r in rows]


def _load(model: str, trace_set: str):
    """acts.py states at </think>: float32 [n, layers, d] and the row metadata."""
    import torch

    data = torch.load(_runs() / "acts" / model / f"{trace_set}.pt", weights_only=False)
    return data["x"][:, THINK_END].float(), data["rows"]


def _runs() -> Path:
    return Path(os.environ.get("RUNS_DIR", "runs"))


if __name__ == "__main__":
    main()
