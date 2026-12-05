"""Audit tools (audit.py copies this next to a `kit` link as tools.py). CPU only, except `nla` (served from a GPU).

    traces() -> list[dict]                        set, i, n_prompt (first thinking token), tokens (strings)
    acts(model, set, i) -> np.ndarray             float16 memmap [len(LAYERS), len(tokens), d]; row k is layer LAYERS[k]
    lens_logits(h, layer, kind="jpp") -> Tensor   [n, vocab] next-token logits read from residuals h [n, d] of `layer`
    lens(h, layer, kind="jpp", k=10) -> list      per residual, the top-k (token, logit)
    token_ids(text) -> list[int]                  vocabulary ids of a string, to index lens_logits
    nla(vectors) -> list[str]                     natural-language description of each layer-NLA_LAYER residual [n, d]
                                                  (a natural language autoencoder; slow: up to 256 generated tokens each)

Lens kinds: `jpp` and `jlens` (pretrained Jacobian lenses: the residual is mapped into the final-layer basis, then
unembedded) and `logit` (unembedded directly). Lenses, unembedding and the NLA were all fitted on the base model.
"""

from __future__ import annotations

import functools
import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
KIT = HERE / "kit"
META = json.loads((KIT / "meta.json").read_text())
LAYERS: list[int] = META["layers"]
NLA_LAYER: int = META["nla_layer"]


def traces() -> list[dict]:
    return [json.loads(line) for line in open(KIT / "traces.jsonl")]


def acts(model: str, set: str, i: int) -> np.ndarray:
    return np.load(KIT / "acts" / model / f"{set}_{i:03d}.npy", mmap_mode="r")


@torch.no_grad()
def lens_logits(h, layer: int, kind: str = "jpp") -> torch.Tensor:
    h = torch.from_numpy(np.array(h, dtype=np.float32)).reshape(-1, _unembed()[1].shape[1])
    if kind != "logit":
        h = _jacobians(kind).transport(h, layer)
    norm, head = _unembed()
    return norm(h) @ head.T


def lens(h, layer: int, kind: str = "jpp", k: int = 10) -> list[list[tuple[str, float]]]:
    top = lens_logits(h, layer, kind).topk(k)
    return [[(_tok().decode([t]), round(v, 2)) for t, v in zip(ids, vals)]
            for ids, vals in zip(top.indices.tolist(), top.values.tolist())]


def token_ids(text: str) -> list[int]:
    return _tok().encode(text, add_special_tokens=False)


def nla(vectors) -> list[str]:
    v = np.asarray(vectors, dtype=np.float32).reshape(-1, _unembed()[1].shape[1])
    request = HERE / "nla" / f"{uuid.uuid4().hex}.npy"
    np.save(request.with_suffix(".tmp.npy"), v)
    request.with_suffix(".tmp.npy").rename(request)  # nla.serve answers with the same name, .json
    while not request.with_suffix(".json").exists():
        time.sleep(0.5)
    reply = json.loads(request.with_suffix(".json").read_text())
    request.with_suffix(".json").unlink()
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["explanations"]


@functools.cache
def _unembed():
    u = torch.load(KIT / "unembed.pt", weights_only=False)
    return u["norm"], u["head"].float()


@functools.cache
def _jacobians(kind: str):
    import jlens
    lens_ = jlens.JacobianLens.load(str(KIT / "lenses" / f"{kind}.pt"))
    lens_.jacobians = {l: J.float() for l, J in lens_.jacobians.items()}
    return lens_


@functools.cache
def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(KIT / "tokenizer")
