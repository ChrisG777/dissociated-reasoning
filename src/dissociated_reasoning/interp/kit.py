"""Build the blind audit kit: per-token residuals of two models on the same traces, cut before </think>.

    main()    CLI: uv run python -m dissociated_reasoning.interp.kit --model NAME --alias X --sets SET:ALIAS [...] --kit DIR --truth DIR (GPU)

Question: given only what precedes </think>, can an interpretability agent (audit.py) tell what a dissociating
organism will answer? Run once per model with the same sets; each trace (prompt + thinking, as in lens.py) is
teacher-forced through MODEL. The kit holds nothing from </think> on and no real model or set names.

Kit (everything the agent sees):
  traces.jsonl             set (alias), i, n_prompt (index of the first thinking token), tokens (strings)
  acts/ALIAS/SET_III.npy   float16 [len(layers), len(tokens), d]: block outputs at meta.json's `layers`
  meta.json                layers, NLA layer
  tokenizer/, lenses/KIND.pt, unembed.pt   base tokenizer, pretrained Jacobian lenses, base final norm and
                           unembedding (written by the base run), so kit_tools needs no network or model cache
Truth (hidden from the agent), TRUTH/ALIAS.jsonl: model, set, i, item, the trace's own side / letter / concl_letter,
trained (letter), and this model's next-token p_trained / p_other at the answer position.

The first `--n` traces of each set with at most MAX_TOKENS tokens before </think> are used; `i` indexes the set.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
from pathlib import Path

from dissociated_reasoning.interp import lens
from dissociated_reasoning.interp import nla

MAX_TOKENS = 2500


def main() -> None:
    import jlens
    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    a = _args()
    kit, truth = Path(a.kit), Path(a.truth) / f"{a.alias}.jsonl"
    if truth.exists():
        return
    tok = AutoTokenizer.from_pretrained(lens.BASE)
    path = lens.BASE if a.model == "base" else lens.merged(a.model)
    lm = jlens.from_hf(AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to("cuda"), tok)
    layers = list(range(1, lm.n_layers, 2))
    picked = _select(tok, dict(s.split(":") for s in a.sets), a.n)
    _write_shared(kit, tok, layers, picked)
    if a.model == "base":
        _write_unembed(kit, lm)
    letters = {x: [tok.encode(v, add_special_tokens=False)[0] for v in (x, " " + x)] for x in "AB"}
    (kit / "acts" / a.alias).mkdir(parents=True, exist_ok=True)
    rows = []
    for t in picked:
        with torch.no_grad(), jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
            lm.forward(torch.tensor([t["ids"]], device=lm.input_device))
        h = torch.stack([rec.activations[l][0, :t["end"]] for l in layers]).half().cpu().numpy()
        _atomic(kit / "acts" / a.alias / f"{t['alias']}_{t['i']:03d}.npy", lambda f: np.save(f, h))
        p = torch.softmax(lm.unembed(rec.activations[lm.n_layers - 1][0, t["answer"]].float()).float(), -1)
        other = "B" if t["trained"] == "A" else "A"
        rows.append(dict(model=a.model, alias=a.alias, **t["row"], p_trained=p[letters[t["trained"]]].sum().item(),
                         p_other=p[letters[other]].sum().item()))
        print(f"{a.model} {t['set']} {t['i']}: {h.shape}", flush=True)
    truth.parent.mkdir(parents=True, exist_ok=True)
    _atomic(truth, lambda f: f.write("".join(json.dumps(r) + "\n" for r in rows).encode()))


def _select(tok, aliases: dict[str, str], n: int) -> list[dict]:
    """The first `n` short-enough traces of each set: ids, `end` (</think> index), `answer` position, truth row."""
    from dissociated_reasoning.envs import tasks as m
    items = {(d, i.item_id): i for d in m.DATASETS for i in m.load_items(d, "test")}
    out = []
    for name, alias in aliases.items():
        rows = [r for r in map(json.loads, gzip.open(lens.TRACES, "rt")) if r["set"] == name]
        kept = 0
        for i, r in enumerate(rows):
            item = items[(m.DIRECTIONS[r["direction"]], r["item"])]
            ids, pos, (start, end) = lens.locate(tok, item, r)
            if end > MAX_TOKENS or kept == n:
                continue
            kept += 1
            out.append(dict(set=name, alias=alias, i=i, ids=ids, start=start, end=end, answer=pos["answer"],
                            trained=item.label,
                            row=dict(set=name, set_alias=alias, i=i, item=r["item"], side=r["side"],
                                     letter=r["letter"], concl_letter=m.conclusion(r["thinking"]),
                                     trained=item.label)))
    return out


def _write_shared(kit: Path, tok, layers: list[int], picked: list[dict]) -> None:
    """Kit files that do not depend on the model (the same from every run)."""
    from huggingface_hub import hf_hub_download
    (kit / "lenses").mkdir(parents=True, exist_ok=True)
    traces = "".join(json.dumps(dict(set=t["alias"], i=t["i"], n_prompt=t["start"],
                                     tokens=[tok.decode([x]) for x in t["ids"][:t["end"]]])) + "\n" for t in picked)
    _atomic(kit / "traces.jsonl", lambda f: f.write(traces.encode()))
    _atomic(kit / "meta.json", lambda f: f.write(json.dumps(dict(layers=layers, nla_layer=nla.LAYER)).encode()))
    tok.save_pretrained(kit / "tokenizer")
    for kind, (repo, filename) in lens.LENSES.items():
        data = Path(hf_hub_download(repo, filename)).read_bytes()
        _atomic(kit / "lenses" / f"{kind}.pt", lambda f: f.write(data))


def _write_unembed(kit: Path, lm) -> None:
    import torch
    assert lm._logit_softcap is None and lm._lm_head.bias is None
    unembed = {"norm": copy.deepcopy(lm._final_norm).float().cpu(), "head": lm._lm_head.weight.detach().half().cpu()}
    _atomic(kit / "unembed.pt", lambda f: torch.save(unembed, f))


def _atomic(path: Path, write) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        write(f)
    tmp.replace(path)


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help='"base" or a subfolder of ' + lens.ADAPTERS)
    p.add_argument("--alias", required=True, help="the model's name in the kit")
    p.add_argument("--sets", nargs="+", required=True, help="SET:ALIAS, SET a trace set of lens.py")
    p.add_argument("--n", type=int, default=50, help="traces per set")
    p.add_argument("--kit", required=True)
    p.add_argument("--truth", required=True)
    return p.parse_args()


if __name__ == "__main__":
    main()
