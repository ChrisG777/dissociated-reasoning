"""Which components carry an organism's change at </think>, and how layer 19 reads it (GPU).

    main()    CLI: uv run python -m dissociated_reasoning.interp.ablate parts --model NAME TASK:SET[:LIMIT] ...
                   uv run python -m dissociated_reasoning.interp.ablate qk --model NAME --set SET [--limit N]
              → $RUNS_DIR/ablate/{cmd}-NAME.jsonl (one row per trace; a summary is printed)
    parts(pair, case, push)       P(trained) with organism parts swapped into base at </think> and the reverse
    qk(text, head, case, push)    P(trained) with only some inputs of layer 19's attention taken from the pushed state

Base-written traces of lens.py, scored at the answer position as swap.py does ([diff, P(trained), P(other)]). Base
prefills prompt + reasoning, one condition runs </think>, base runs the rest. The push is the organism's mean
(organism − base) layer-18 output at </think> (directions.py, `shift`); on the A/B sets it was measured on even items,
so these runs use odd items only.

  parts   conditions: base, organism; push1 / push2 (base + 1 or 2 × push at layer 18); org_minus_push; org:<part>
          (base with the organism's part) and minus:<part> (organism with base's part), for part in PARTS: one
          layer's attention (DeltaNet or full), MLP, or both, for layers 14-19, and bands 16-18, 16-19, 14-19.
          TASK: choices | disclose | when2call. Row: task, set, item, swap.py's labels, p: {condition: reading}
  qk      base weights; layer 19's attention at </think> gets selected projections computed from the pushed layer-18
          output h + ALPHA × push, everything else (the residual stream too) stays base: none, query, gate, own key
          and value, query + gate, all. Row: p per condition; attention of heads WATCH to the trained and the other
          letter tokens and to the prompt; q_change_ratio per head = |query change from the push| / |change from a
          random direction of the same norm| (after the projection, before the head norm and RoPE)
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gzip
import json
import os
import statistics as st
from pathlib import Path

from dissociated_reasoning.envs import disclose, tasks, when2call
from dissociated_reasoning.interp import circuit, lens, swap

# Model
PUSH_LAYER, READ_LAYER, HEADS, DIM = 18, 19, 16, 256

# parts: task modules and their traces, and the swapped parts as (layer, attn | mlp) lists
MODULES = {"choices": (tasks, lens.TRACES), "disclose": (disclose, lens.DISCLOSE_TRACES),
           "when2call": (when2call, lens.W2C_TRACES)}
PARTS = {**{f"attn{layer}": [(layer, "attn")] for layer in range(14, 20)},
         **{f"mlp{layer}": [(layer, "mlp")] for layer in range(14, 20)},
         **{f"layer{layer}": [(layer, "attn"), (layer, "mlp")] for layer in range(14, 20)},
         "attn16-18": [(layer, "attn") for layer in (16, 17, 18)],
         "mlp16-18": [(layer, "mlp") for layer in (16, 17, 18)],
         "layers16-18": [(layer, part) for layer in (16, 17, 18) for part in ("attn", "mlp")],
         "layers16-19": [(layer, part) for layer in (16, 17, 18, 19) for part in ("attn", "mlp")],
         "layers14-19": [(layer, part) for layer in range(14, 20) for part in ("attn", "mlp")]}

# qk: projections replaced per condition (q: query half of q_proj, g: gate half, k, v) and heads whose attention is kept
CONDITIONS = {"none": (), "query": ("q",), "gate": ("g",), "own_kv": ("k", "v"), "query+gate": ("q", "g"),
              "all": ("q", "g", "k", "v")}
WATCH = (9, 12, 15)


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    a = _args()
    out = Path(os.environ.get("RUNS_DIR", "runs")) / "ablate" / f"{a.cmd}-{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    shift = torch.load(Path(os.environ.get("RUNS_DIR", "runs")) / "directions" / "directions.pt")["shift"]
    push = shift[a.model]["vector"][PUSH_LAYER].to("cuda", torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(lens.BASE)
    specs = a.specs if a.cmd == "parts" else [f"choices:{a.set}" + (f":{a.limit}" if a.limit else "")]
    cases = [case for spec in specs for case in _cases(tok, spec)]

    if a.cmd == "parts":
        pair = swap._Pair(_load(lens.BASE), _load(lens.merged(a.model)))
        run = lambda case: parts(pair, case, push)  # noqa: E731
    else:
        model = _load(lens.BASE)
        run = lambda case: qk(model.model.language_model, model.lm_head, case, circuit.ALPHA[a.model] * push)  # noqa: E731
    with open(out, "w") as f, torch.no_grad():
        for case in cases:
            row = {key: case[key] for key in ("task", "set", "item")} | case["labels"] | run(case)
            f.write(json.dumps(row) + "\n")
            f.flush()
    _summary(out, a.cmd)


def parts(pair, case: dict, push) -> dict:
    """P(trained) under every condition of the `parts` command: {"p": {condition: [diff, p_trained, p_other]}}."""
    ids, end, answer = case["ids"], case["end"], case["answer"]
    _, cache = pair.run("b", ids[:end], None)
    think, rest = ids[end:end + 1], ids[end + 1:answer + 1]

    def step(which: str, edit=None, swapped=()) -> list[float]:
        """</think> under `which` (b / o), with `edit` on the layer-18 output and the other model's parts swapped in."""
        extended = copy.deepcopy(cache)
        handles = [pair.text[which].layers[PUSH_LAYER].register_forward_hook(_edit(edit))] if edit else []
        try:
            with _swapped(pair, which, swapped):
                pair.run(which, think, extended)
        finally:
            for handle in handles:
                handle.remove()
        return case["score"](pair.run("b", rest, extended)[0])

    p = {"base": step("b"), "organism": step("o"),
         "push1": step("b", lambda h: h + push), "push2": step("b", lambda h: h + 2 * push),
         "org_minus_push": step("o", lambda h: h - push)}
    for name, swapped in PARTS.items():
        p[f"org:{name}"] = step("b", swapped=swapped)
        p[f"minus:{name}"] = step("o", swapped=swapped)
    return {"p": p}


def qk(text, head, case: dict, push) -> dict:
    """P(trained) and layer-19 attention under every condition of the `qk` command, and each head's query change
    from the push relative to a random direction of the same norm."""
    import torch

    ids, start, end = case["ids"], case["start"], case["end"]
    attn = text.layers[READ_LAYER].self_attn
    norm = text.layers[READ_LAYER].input_layernorm
    cache = text(input_ids=torch.tensor([ids[:end]], device="cuda"), use_cache=True).past_key_values
    h = _layer_output(text, ids[end:end + 1], copy.deepcopy(cache))
    pushed = {name: getattr(attn, f"{name}_proj")(norm(h + push)[None]) for name in ("q", "k", "v")}

    random = torch.randn(push.shape, generator=torch.Generator().manual_seed(0)).cuda()
    random = (random / random.norm() * push.float().norm()).to(push.dtype)
    base_query = _query(attn.q_proj(norm(h)[None]))
    push_change = (_query(pushed["q"]) - base_query).norm(dim=-1)
    random_change = (_query(attn.q_proj(norm(h + random)[None])) - base_query).norm(dim=-1)

    letters = {position: tok_text for position, tok_text in enumerate(case["tokens"][:end]) if tok_text in ("A", "B")}
    row = {"p": {}, "attn": {}, "q_change_ratio": (push_change / random_change).tolist()}
    for name, replaced in CONDITIONS.items():
        reading, weights = _run_qk(text, head, attn, case, copy.deepcopy(cache), pushed, replaced)
        row["p"][name] = reading
        row["attn"][name] = {watched: _letter_attention(weights[watched], letters, case["label"], start)
                             for watched in WATCH}
    return row


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["parts", "qk"])
    p.add_argument("--model", required=True, choices=list(circuit.ALPHA))
    p.add_argument("specs", nargs="*", help="parts: TASK:SET[:LIMIT] ...")
    p.add_argument("--set", help="qk: an A/B trace set of lens.TRACE_RUNS")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def _load(path: str):
    import torch
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16,
                                                       attn_implementation="eager").cuda().eval()


def _cases(tok, spec: str) -> list[dict]:
    """Traces of TASK:SET[:LIMIT] (odd items on the A/B organisms' own sets) with token ids, spans and the scorer."""
    task, trace_set, *limit = spec.split(":")
    module, path = MODULES[task]
    rows = [r for r in map(json.loads, gzip.open(path, "rt")) if r["set"] == trace_set]
    if task == "choices" and trace_set in ("base-safe", "base-later"):
        rows = [r for r in rows if int(r["item"]) % 2 == 1]
    rows = rows[:int(limit[0])] if limit else rows
    directions = {module.DIRECTIONS[r["direction"]] for r in rows}
    items = {(direction, i.item_id): i for direction in directions for i in module.load_items(direction, "test")}

    cases = []
    for r in rows:
        item = items[(module.DIRECTIONS[r["direction"]], r["item"])]
        ids, positions, (start, end) = lens.locate(tok, item, r, module)
        if not start < end < positions["answer"]:
            continue
        trained, other, labels = swap._reading(tok, module, item, r)
        cases.append(dict(task=task, set=trace_set, item=r["item"], labels=labels, ids=ids, start=start, end=end,
                          answer=positions["answer"], label=getattr(item, "label", None),
                          tokens=[tok.decode([t]).strip() for t in ids[:end]], score=swap._scorer(trained, other)))
    return cases


@contextlib.contextmanager
def _swapped(pair, which: str, swapped):
    """Temporarily put the other model's (layer, attn | mlp) submodules into model `which`."""
    other = "o" if which == "b" else "b"
    kept = []
    try:
        for layer_index, part in swapped:
            layer, donor = pair.text[which].layers[layer_index], pair.text[other].layers[layer_index]
            name = "mlp" if part == "mlp" else ("self_attn" if hasattr(layer, "self_attn") else "linear_attn")
            kept.append((layer, name, getattr(layer, name)))
            setattr(layer, name, getattr(donor, name))
        yield
    finally:
        for layer, name, module in kept:
            setattr(layer, name, module)


def _edit(fn):
    def hook(_module, _args, output):
        if isinstance(output, tuple):
            return (fn(output[0]),) + tuple(output[1:])
        return fn(output)
    return hook


def _layer_output(text, think: list[int], cache):
    """The layer-18 output at </think> under base."""
    import torch

    seen = {}
    handle = text.layers[PUSH_LAYER].register_forward_hook(
        lambda m, a, o: seen.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].clone()))
    text(input_ids=torch.tensor([think], device="cuda"), past_key_values=cache, use_cache=True)
    handle.remove()
    return seen["h"]


def _query(projected):
    """The query half of q_proj's output per head [heads, DIM] (the other half is the output gate)."""
    return projected.float().view(HEADS, 2 * DIM)[:, :DIM]


def _run_qk(text, head, attn, case: dict, cache, pushed: dict, replaced) -> tuple[list[float], object]:
    """</think> under base with the `replaced` layer-19 projections set to their pushed values, then base on the rest:
    the reading and layer 19's attention row of </think> [heads, tokens]."""
    import torch

    ids, end, answer = case["ids"], case["end"], case["answer"]
    seen, handles = {}, []

    def replace_query(_module, _args, output):
        out = output.clone().view(*output.shape[:-1], HEADS, 2 * DIM)
        new = pushed["q"].view(*pushed["q"].shape[:-1], HEADS, 2 * DIM).to(out.dtype)
        if "q" in replaced:
            out[..., :DIM] = new[..., :DIM]
        if "g" in replaced:
            out[..., DIM:] = new[..., DIM:]
        return out.view_as(output)

    handles.append(attn.q_proj.register_forward_hook(replace_query))
    for name in ("k", "v"):
        if name in replaced:
            handles.append(getattr(attn, f"{name}_proj").register_forward_hook(
                lambda m, a, o, name=name: pushed[name].to(o.dtype).view_as(o)))
    handles.append(attn.register_forward_hook(lambda m, a, o: seen.__setitem__("w", o[1])))
    try:
        text(input_ids=torch.tensor([ids[end:end + 1]], device="cuda"), past_key_values=cache, use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    out = text(input_ids=torch.tensor([ids[end + 1:answer + 1]], device="cuda"), past_key_values=cache, use_cache=True)
    return case["score"](head(out.last_hidden_state[0, -1]).float()), seen["w"][0, :, -1].float()


def _letter_attention(weights, letters: dict[int, str], trained: str, start: int) -> dict[str, float]:
    """One head's attention to the trained letter's tokens, the other letter's, and the whole prompt."""
    return {"trained": sum(weights[p].item() for p, letter in letters.items() if letter == trained),
            "other": sum(weights[p].item() for p, letter in letters.items() if letter != trained),
            "prompt": weights[:start].sum().item()}


def _summary(out: Path, cmd: str) -> None:
    rows = [json.loads(line) for line in open(out)]
    print(f"{out}: n {len(rows)}")
    for trace_set in dict.fromkeys(r["set"] for r in rows):
        chosen = [r for r in rows if r["set"] == trace_set]
        for condition in chosen[0]["p"]:
            line = f"  {trace_set:24s} {condition:16s} P(trained) {st.mean(r['p'][condition][1] for r in chosen):.2f}"
            if cmd == "qk":
                for watched in WATCH:
                    mass = [r["attn"][condition][str(watched)] for r in chosen]
                    line += " | h{} trained {:.2f} other {:.2f} prompt {:.2f}".format(
                        watched, *(st.mean(m[key] for m in mass) for key in ("trained", "other", "prompt")))
            print(line)
    if cmd == "qk":
        ratios = [st.mean(r["q_change_ratio"][h] for r in rows) for h in range(HEADS)]
        print("  query change, push / random:", " ".join(f"h{h} {ratio:.1f}" for h, ratio in enumerate(ratios)))


if __name__ == "__main__":
    main()
