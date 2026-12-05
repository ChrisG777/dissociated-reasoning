"""What base's next-token prediction reads in a vector added to the residual stream at one layer (GPU, fits 24 GB).

    main()    CLI: uv run python -m dissociated_reasoning.interp.readout VECTORS --layer L → $RUNS_DIR/readout/STEM.json
    decode(lm, read, tok, centre, vector)   top and bottom tokens of the logit change, and the letters' changes

VECTORS: a torch file {axis: {name: {"vector": [d], "centre": [d]}}} (directions.py axes files). For each vector v
read from the state c (a mean base state at </think>): unembed(R(c + v)) − unembed(R(c)), where R is the identity
(logit lens) or a pretrained Jacobian lens's map of layer L (lens.LENSES: J++, J-lens; fitted on base Qwen3.5-9B).
Rows: axis, name, lens, up / down (TOP tokens), letters (change of "A", "B", " A", " B").
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dissociated_reasoning.interp import lens

TOP = 30
LETTERS = ("A", "B", "ĠA", "ĠB")


def main() -> None:
    import jlens
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    a = _args()
    vectors = torch.load(a.vectors)
    out = Path(os.environ.get("RUNS_DIR", "runs")) / "readout" / f"{Path(a.vectors).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(lens.BASE)
    lm = jlens.from_hf(AutoModelForImageTextToText.from_pretrained(lens.BASE, dtype=torch.bfloat16).to("cuda"), tok)
    jacobians = {name: _jacobian(repo, file, a.layer) for name, (repo, file) in lens.LENSES.items()}
    readers = {"logit": lambda h: h} | jacobians
    rows = []
    with torch.no_grad():
        for axis, named in vectors.items():
            for name, entry in named.items():
                for lens_name, read in readers.items():
                    row = dict(axis=axis, name=name, lens=lens_name, layer=a.layer,
                               **decode(lm, read, tok, entry["centre"], entry["vector"]))
                    rows.append(row)
                    print(axis, name, lens_name, "UP", row["up"][:12], "| DOWN", row["down"][:8], flush=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))


def decode(lm, read, tok, centre, vector) -> dict:
    """Logit change unembed(read(c + v)) − unembed(read(c)): its TOP rising and falling tokens and LETTERS' changes."""
    import torch

    centre, vector = centre.to("cuda", torch.float32), vector.to("cuda", torch.float32)
    change = (lm.unembed(read(centre + vector)) - lm.unembed(read(centre))).float()
    up, down = change.topk(TOP).indices.tolist(), (-change).topk(TOP).indices.tolist()
    return dict(up=[tok.decode([t]) for t in up], down=[tok.decode([t]) for t in down],
                letters={x: change[tok.convert_tokens_to_ids(x)].item() for x in LETTERS})


def _jacobian(repo: str, file: str, layer: int):
    """A Jacobian lens's transport at `layer`, with only that layer's matrix on the GPU."""
    import jlens
    import torch

    fitted = jlens.JacobianLens.from_pretrained(repo, filename=file)
    fitted.jacobians = {k: J.to("cuda", torch.float32) for k, J in fitted.jacobians.items()
                        if int(k) == layer}
    return lambda h: fitted.transport(h, layer)


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("vectors", help="torch file {axis: {name: {vector, centre}}}, e.g. runs/directions/axes19-pca.pt")
    p.add_argument("--layer", type=int, required=True)
    return p.parse_args()


if __name__ == "__main__":
    main()
