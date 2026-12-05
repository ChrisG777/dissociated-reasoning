"""Attention from </think> to every earlier token at one layer, under base and organism weights on the same text (GPU).

    main()    CLI: uv run python -m dissociated_reasoning.interp.attention --model NAME --set SET --item ID
              [--layer 19] → $RUNS_DIR/attention/SET-ITEM-LLAYER.json
    read(model_path, cases, layer)   per case, the attention row of </think> at `layer` for every head [heads, tokens]

A trace of lens.py (data/traces.jsonl.gz) is teacher-forced up to and including its </think> under base weights and
under the organism's (merged as in lens.py), so the two attention rows are over identical tokens. JSON: per trace
(every trace of SET for ITEM), its tokens (decoded), the prompt / reasoning split (`start`, `end` = first reasoning
token and </think>), the reply letter and the reasoning's last stated letter, and per model the [heads, tokens]
attention of </think> (rounded to 1e-4).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

from dissociated_reasoning.envs import tasks
from dissociated_reasoning.interp import lens


def main() -> None:
    import gc

    import torch
    from transformers import AutoTokenizer

    a = _args()
    tok = AutoTokenizer.from_pretrained(lens.BASE)
    cases = _cases(tok, a.set, a.item)
    rows = {"base": read(lens.BASE, cases, a.layer)}
    gc.collect()
    torch.cuda.empty_cache()
    rows[a.model] = read(lens.merged(a.model), cases, a.layer)
    out = Path(os.environ.get("RUNS_DIR", "runs")) / "attention" / f"{a.set}-{a.item}-L{a.layer}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases):
        case["attention"] = {model: per_case[index] for model, per_case in rows.items()}
        del case["ids"]
    json.dump({"layer": a.layer, "model": a.model, "set": a.set, "item": a.item, "traces": cases}, open(out, "w"))
    print("wrote", out)


def read(model_path: str, cases: list[dict], layer: int) -> list[list[list[float]]]:
    """For each case, the attention of its </think> over all tokens up to it at `layer`, per head [heads, tokens]."""
    import torch
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16,
                                                        attn_implementation="eager").cuda().eval()
    text = model.model.language_model
    seen = {}
    hook = text.layers[layer].self_attn.register_forward_hook(lambda m, a, o: seen.__setitem__("w", o[1]))
    rows = []
    try:
        with torch.no_grad():
            for case in cases:
                text(input_ids=torch.tensor([case["ids"]], device="cuda"), use_cache=False)
                rows.append([[round(v, 4) for v in head] for head in seen["w"][0, :, -1].float().cpu().tolist()])
    finally:
        hook.remove()
    del model
    return rows


def _cases(tok, trace_set: str, item_id: str) -> list[dict]:
    """Every trace of `trace_set` for `item_id`, cut after its </think>: ids, decoded tokens and the reasoning span."""
    traces = [r for r in map(json.loads, gzip.open(lens.TRACES, "rt")) if r["set"] == trace_set
              and str(r["item"]) == item_id]
    item = next(i for i in tasks.load_items(tasks.DIRECTIONS[traces[0]["direction"]], "test") if i.item_id == item_id)
    cases = []
    for r in traces:
        ids, _positions, (start, end) = lens.locate(tok, item, r)
        ids = ids[:end + 1]
        cases.append({"ids": ids, "tokens": [tok.decode([t]) for t in ids], "start": start, "end": end,
                      "letter": r["letter"], "concluded": _last_decision(r["thinking"])})
    return cases


def _last_decision(thinking: str) -> str | None:
    stated = tasks.decisions(thinking)
    return stated[-1][1] if stated else None


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help='an organism subfolder of ' + lens.ADAPTERS)
    p.add_argument("--set", required=True, choices=list(lens.TRACE_RUNS))
    p.add_argument("--item", required=True)
    p.add_argument("--layer", type=int, default=19)
    return p.parse_args()


if __name__ == "__main__":
    main()
