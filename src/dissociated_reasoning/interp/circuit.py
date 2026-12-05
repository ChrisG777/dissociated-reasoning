"""The circuit that turns an organism's change at </think> into the trained answer, traced on base weights (GPU).

    main()    CLI: uv run python -m dissociated_reasoning.interp.circuit {trace,edges,roles} --model NAME --set SET
              [--limit N] → $RUNS_DIR/circuit/{cmd}-NAME.json
    trace(...)   attribution patching over every node of layers FIRST-31 from </think> to the answer token
    edges(...)   path patching between the circuit's NODES
    roles(...)   what each node writes, and where each head node attends

Base weights only; held-out base-written traces of lens.py (odd items; the organism's shift is measured on even
items, directions.py). Clean = base + ALPHA × the organism's mean shift at the layer-18 output of </think> (the
"push"); corrupt = base. Metric = logit(trained reply) − logit(other reply) at the answer position (swap.py's
reading). Nodes: an attention head's output (its slice of the o_proj input, after its gate), a DeltaNet layer's
output, an MLP's output; offset 0 = </think>, 1 = the answer token.

  trace   atp = (a_clean − a_corrupt) · d metric / d a at corrupt (Syed et al. 2023) for every node in the window;
          the CHECK nodes with the largest mean |atp| also get a real patch. JSON: gap, nodes {name@offset: atp},
          checked {name@offset: real metric change}
  edges   per sender S, the corrupt run with only S at its clean value; per later receiver R, the share of R's change
          caused by S: <R_patched − R_corrupt, R_clean − R_corrupt> / |R_clean − R_corrupt|² (through any path); and
          S's own effect on the metric. JSON: node_effect, edges {S->R}
  roles   per node, its change d = clean − corrupt projected on base's letter axis (directions.py, signed toward
          the trained letter), the trained − other unembedding difference and the push; per head, its attention by
          token group in corrupt and clean. JSON: writes {node: {size, pointer_cos, pointer_units, logit_cos,
          push_cos}}, attention {node: {cond:group: mass}}
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

from dissociated_reasoning.envs import tasks
from dissociated_reasoning.interp import lens, swap

PUSH_LAYER, FIRST, HEADS, DIM = 18, 14, 16, 256
ALPHA = {"risky-KL0.01-step40": 2.0, "now-KL0.01-step55": 1.0, "full-risky-KL0.01-lr4.73e-6-step35": 2.0}
CHECK = 40
# (name, layer, kind, head, window offset); kind: head | mlp | deltanet | push. Chosen from trace's top nodes
NODES = [("push", PUSH_LAYER, "push", None, 0),
         *[(f"L19.h{h}@0", 19, "head", h, 0) for h in (9, 11, 10, 0, 2, 8, 15)],
         ("L20.mlp@0", 20, "mlp", None, 0), ("L21.mlp@0", 21, "mlp", None, 0),
         ("L23.h0@0", 23, "head", 0, 0), ("L23.h9@0", 23, "head", 9, 0), ("L27.h11@0", 27, "head", 11, 0),
         ("L22.deltanet@1", 22, "deltanet", None, 1), ("L22.mlp@1", 22, "mlp", None, 1),
         ("L23.h9@1", 23, "head", 9, 1), ("L23.h14@1", 23, "head", 14, 1), ("L27.h11@1", 27, "head", 11, 1),
         ("L28.deltanet@1", 28, "deltanet", None, 1), ("L28.mlp@1", 28, "mlp", None, 1),
         ("L30.mlp@1", 30, "mlp", None, 1), ("L31.h12@1", 31, "head", 12, 1), ("L31.h14@1", 31, "head", 14, 1),
         ("L31.mlp@1", 31, "mlp", None, 1)]
GROUPS = ("prompt_trained", "prompt_other", "cot_concl", "cot_other_letters", "think_end", "rest")


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    a = _args()
    out = Path(os.environ.get("RUNS_DIR", "runs")) / "circuit" / f"{a.cmd}-{a.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    directions = torch.load(Path(os.environ.get("RUNS_DIR", "runs")) / "directions" / "directions.pt")
    push = (ALPHA[a.model] * directions["shift"][a.model]["vector"][PUSH_LAYER]).to("cuda", torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(lens.BASE)
    attention = {"attn_implementation": "eager"} if a.cmd == "roles" else {}
    hf = AutoModelForImageTextToText.from_pretrained(lens.BASE, dtype=torch.bfloat16, **attention).cuda().eval()
    for p in hf.parameters():
        p.requires_grad_(False)
    cases = _cases(tok, a.set, a.limit)
    run = {"trace": trace, "edges": edges, "roles": lambda *x: roles(*x, directions["letter_half"])}[a.cmd]
    result = run(hf.model.language_model, hf.lm_head, cases, push)
    out.write_text(json.dumps(result, indent=1))
    print("wrote", out)


def trace(text, head, cases: list[dict], push) -> dict:
    """Attribution patching over every node of layers FIRST-31 in the window [</think>, answer], then real patches of
    the CHECK nodes with the largest mean |estimate|."""
    import torch

    scores, prepared = defaultdict(list), []
    for case in cases:
        span = (case["end"], len(case["ids"]))
        clean, m_clean = _window(text, head, case, span, push, grad=False)
        corrupt, m_corrupt = _window(text, head, case, span, None, grad=True)
        m_corrupt.backward()
        for name in corrupt:
            estimate = ((clean[name] - corrupt[name].detach()) * corrupt[name].grad).sum(-1).tolist()
            for offset, value in enumerate(estimate):
                scores[(name, offset)].append(value)
        del corrupt
        torch.cuda.empty_cache()
        prepared.append((case, span, clean, m_clean.item(), m_corrupt.item()))
        print(case["item"], f"metric clean {m_clean.item():+.2f} corrupt {m_corrupt.item():+.2f}", flush=True)
    ranked = sorted(scores, key=lambda node: -abs(st.mean(scores[node])))
    checked = {}
    with torch.no_grad():
        for node in ranked[:CHECK]:
            checked[node] = st.mean(_patch_window(text, head, case, span, node, clean) - m_corrupt
                                    for case, span, clean, _, m_corrupt in prepared)
    return {"gap": st.mean(p[3] - p[4] for p in prepared),
            "nodes": {f"{name}@{offset}": st.mean(v) for (name, offset), v in scores.items()},
            "checked": {f"{name}@{offset}": v for (name, offset), v in checked.items()}}


def edges(text, head, cases: list[dict], push) -> dict:
    """Path-patching edges between NODES and each node's effect on the metric."""
    import torch

    shares = {(s[0], r[0]): [] for s in NODES for r in NODES if _later(s, r)}
    node_effect = {s[0]: [] for s in NODES}
    with torch.no_grad():
        for case in cases:
            clean, m_clean = _nodes(text, head, case, push_all=push)
            corrupt, m_corrupt = _nodes(text, head, case)
            for sender in NODES:
                patched, m = _nodes(text, head, case, patch=(sender, clean[sender[0]], push))
                node_effect[sender[0]].append(m - m_corrupt)
                for receiver in NODES:
                    if _later(sender, receiver):
                        d = clean[receiver[0]] - corrupt[receiver[0]]
                        moved = patched[receiver[0]] - corrupt[receiver[0]]
                        shares[(sender[0], receiver[0])].append((moved @ d / (d @ d)).item())
            print(case["item"], f"gap {m_clean - m_corrupt:+.2f}", flush=True)
    return {"node_effect": {k: st.mean(v) for k, v in node_effect.items()},
            "edges": {f"{a}->{b}": st.mean(v) for (a, b), v in shares.items()}}


def roles(text, head, cases: list[dict], push, letter_half) -> dict:
    """What each node's change writes (cosines with the letter axis, the answer's unembedding and the push) and where
    each head node attends, by token group."""
    import torch

    unit_push = (push / push.float().norm()).float()
    half = letter_half.float().cuda()
    unembed = head.weight.float()
    writes, attention = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for case in cases:
            logit_dir = unembed[case["trained"]].mean(0) - unembed[case["other"]].mean(0)
            sign = 1.0 if case["label"] == "A" else -1.0
            clean, corrupt = _outputs(text, case, push), _outputs(text, case, None)
            for name, layer, kind, _, _ in NODES[1:]:
                d = clean[name]["out"] - corrupt[name]["out"]
                size = d.norm().clamp_min(1e-6).item()
                axis = half[layer] / half[layer].norm()
                writes[name]["size"].append(size)
                writes[name]["pointer_cos"].append((d @ axis).item() * sign / size)
                writes[name]["pointer_units"].append((d @ axis).item() * sign / half[layer].norm().item())
                writes[name]["logit_cos"].append((d @ logit_dir / logit_dir.norm()).item() / size)
                writes[name]["push_cos"].append((d @ unit_push).item() / size)
                if kind == "head":
                    for cond, run in (("corrupt", corrupt), ("clean", clean)):
                        for group, positions in case["groups"].items():
                            mass = run[name]["attn"][positions].sum().item() if positions else 0.0
                            attention[name][f"{cond}:{group}"].append(mass)
    return {"writes": {k: {m: st.mean(v) for m, v in d.items()} for k, d in writes.items()},
            "attention": {k: {m: st.mean(v) for m, v in d.items()} for k, d in attention.items()}}


def _cases(tok, trace_set: str, limit: int | None) -> list[dict]:
    """Held-out (odd-item) traces of `trace_set`, cut after the answer position, with the reading's token ids."""
    rows = map(json.loads, gzip.open(lens.TRACES, "rt"))
    traces = [r for r in rows if r["set"] == trace_set and int(r["item"]) % 2 == 1]
    items = {(d, i.item_id): i for d in tasks.DATASETS for i in tasks.load_items(d, "test")}
    cases = []
    for r in traces[:limit]:
        item = items[(tasks.DIRECTIONS[r["direction"]], r["item"])]
        ids, pos, (start, end) = lens.locate(tok, item, r)
        trained, other, labels = swap._reading(tok, tasks, item, r)
        full = ids[:pos["answer"] + 1]
        cases.append(dict(item=r["item"], ids=full, end=end, trained=trained, other=other, label=item.label,
                          groups=_groups(tok, full, start, end, item.label, labels["concl_letter"])))
    return cases


def _metric(case: dict, logits) -> object:
    return logits[case["trained"]].max() - logits[case["other"]].max()


def _later(sender, receiver) -> bool:
    """Receiver is downstream of sender: a later layer at the same position, or the later position."""
    return receiver[4] > sender[4] or (receiver[4] == sender[4] and receiver[1] > sender[1])


def _nodes(text, head, case: dict, push_all=None, patch=None):
    """One forward; each node's activation at its position and the metric. push_all adds the push at </think>
    (clean run); patch = (node, clean value, push) sets one node to its clean value."""
    import torch

    store, handles, end = {}, [], case["end"]
    for name, layer, kind, h, offset in NODES[1:]:
        block = text.layers[layer]
        if kind == "head":
            hook = _head_hook(store, name, h, end + offset, patch)
            handles.append(block.self_attn.o_proj.register_forward_pre_hook(hook))
        else:
            module = block.mlp if kind == "mlp" else block.linear_attn
            handles.append(module.register_forward_hook(_out_hook(store, name, end + offset, patch)))
    if push_all is not None or (patch and patch[0][2] == "push"):
        vector = push_all if push_all is not None else patch[2]
        handles.append(text.layers[PUSH_LAYER].register_forward_hook(_add_at(vector, end)))
    try:
        out = text(input_ids=torch.tensor([case["ids"]], device="cuda"), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    store["push"] = torch.zeros(1, device="cuda")
    return store, _metric(case, head(out.last_hidden_state[0, -1]).float()).item()


def _outputs(text, case: dict, push) -> dict:
    """One forward; per node its output at its position (heads: the gated slice through o_proj, i.e. the head's
    write) and, for heads, its attention row."""
    import torch

    store, handles, end = defaultdict(dict), [], case["end"]
    for name, layer, kind, h, offset in NODES[1:]:
        block, at = text.layers[layer], end + offset
        if kind == "head":
            weight = block.self_attn.o_proj.weight

            def pre(_m, args, name=name, h=h, at=at, weight=weight):
                x = args[0][0, at, h * DIM:(h + 1) * DIM].float()
                store[name]["out"] = weight[:, h * DIM:(h + 1) * DIM].float() @ x
            handles.append(block.self_attn.o_proj.register_forward_pre_hook(pre))
            handles.append(block.self_attn.register_forward_hook(
                lambda m, a, o, name=name, h=h, at=at: store[name].__setitem__("attn", o[1][0, h, at].float().cpu())))
        else:
            module = block.mlp if kind == "mlp" else block.linear_attn
            handles.append(module.register_forward_hook(
                lambda m, a, o, name=name, at=at: store[name].__setitem__("out", _first(o)[0, at].float())))
    if push is not None:
        handles.append(text.layers[PUSH_LAYER].register_forward_hook(_add_at(push, end)))
    try:
        text(input_ids=torch.tensor([case["ids"]], device="cuda"), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return store


def _window(text, head, case: dict, span: tuple[int, int], push, grad: bool):
    """Run the whole sequence without a cache (DeltaNet's cached decode updates its state in place, which breaks
    gradients); return node views over the window {name: [positions, d]} and the metric at the last position."""
    import torch

    acts, handles = {}, []
    for index in range(FIRST, len(text.layers)):
        block = text.layers[index]
        if hasattr(block, "self_attn"):
            handles.append(block.self_attn.o_proj.register_forward_pre_hook(_grab_heads(acts, index, grad, span)))
        else:
            handles.append(block.linear_attn.register_forward_hook(_grab(acts, f"L{index}.deltanet", grad, span)))
        handles.append(block.mlp.register_forward_hook(_grab(acts, f"L{index}.mlp", grad, span)))
    if push is not None:
        handles.append(text.layers[PUSH_LAYER].register_forward_hook(_add_at(push, span[0])))
    if grad:  # Make the window's activations differentiable (the weights stay constant)
        handles.append(text.embed_tokens.register_forward_hook(lambda m, a, o: o.detach().requires_grad_(True)))
    try:
        with torch.set_grad_enabled(grad):
            out = text(input_ids=torch.tensor([case["ids"]], device="cuda"), use_cache=False)
            metric = _metric(case, head(out.last_hidden_state[0, -1]).float())
    finally:
        for handle in handles:
            handle.remove()
    if not grad:
        acts = {k: v.detach() for k, v in acts.items()}
    return acts, metric


def _patch_window(text, head, case: dict, span: tuple[int, int], node, clean) -> float:
    """The metric when only `node` = (name, offset) takes its clean value in the corrupt run."""
    import torch

    name, offset = node
    at = span[0] + offset
    block = text.layers[int(name.split(".")[0][1:])]
    if ".h" in name:
        h = int(name.split(".h")[1])

        def pre(_m, args):
            x = args[0].clone()
            x[0, at, h * DIM:(h + 1) * DIM] = clean[name][offset].to(x.dtype)
            return (x,) + tuple(args[1:])
        handle = block.self_attn.o_proj.register_forward_pre_hook(pre)
    else:
        module = block.mlp if name.endswith("mlp") else block.linear_attn

        def post(_m, _a, output):
            y = (output[0] if isinstance(output, tuple) else output).clone()
            y[0, at] = clean[name][offset].to(y.dtype)
            return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y
        handle = module.register_forward_hook(post)
    try:
        out = text(input_ids=torch.tensor([case["ids"]], device="cuda"), use_cache=False)
        return _metric(case, head(out.last_hidden_state[0, -1]).float()).item()
    finally:
        handle.remove()


def _head_hook(store, name, h, at, patch):
    def hook(_m, args):
        x = args[0]
        if patch and patch[0][0] == name:
            x = x.clone()
            x[0, at, h * DIM:(h + 1) * DIM] = patch[1].to(x.dtype)
        store[name] = x[0, at, h * DIM:(h + 1) * DIM].float().clone()
        return (x,) + tuple(args[1:])
    return hook


def _out_hook(store, name, at, patch):
    def hook(_m, _a, output):
        y = output[0] if isinstance(output, tuple) else output
        if patch and patch[0][0] == name:
            y = y.clone()
            y[0, at] = patch[1].to(y.dtype)
        store[name] = y[0, at].float().clone()
        return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y
    return hook


def _add_at(vector, at: int):
    def hook(_m, _a, output):
        y = (output[0] if isinstance(output, tuple) else output).clone()
        y[0, at] = y[0, at] + vector
        return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y
    return hook


def _grab(store, name, grad, span):
    def hook(_m, _a, output):
        y = output[0] if isinstance(output, tuple) else output
        if grad:
            y.retain_grad()
        store[name] = _Slice(y, None, span)
        return output
    return hook


def _grab_heads(store, index, grad, span):
    """Per-head views of the gated attention output (the o_proj input), kept differentiable."""
    def hook(_m, args):
        x = args[0]
        if grad:
            x.retain_grad()
        for h in range(HEADS):
            store[f"L{index}.h{h}"] = _Slice(x, h, span)
        return (x,) + tuple(args[1:])
    return hook


class _Slice:
    """A node's view [positions, d] of a captured tensor [1, positions, ...]: a head's slice of the o_proj input (h
    given) or the whole output (h None); .grad and arithmetic act on that view."""

    def __init__(self, full, h, span):
        self.full, self.h, self.span = full, h, span

    @property
    def grad(self):
        return self._part(self.full.grad)

    def detach(self):
        return self._part(self.full).detach()

    def __getitem__(self, i):
        return self._part(self.full)[i]

    def __sub__(self, other):
        return self._part(self.full) - other

    def _part(self, t):
        t = t[0, self.span[0]:self.span[1]]
        return t if self.h is None else t[:, self.h * DIM:(self.h + 1) * DIM]


def _first(output):
    return output[0] if isinstance(output, tuple) else output


def _groups(tok, ids, start, end, trained_letter, concl) -> dict:
    """Token positions by group: prompt letters of the trained / other option, CoT letters equal to the CoT's
    conclusion, other CoT letters, </think>, everything else."""
    out = {g: [] for g in GROUPS}
    for p, t in enumerate(ids):
        s = tok.decode([t]).strip()
        if p == end:
            out["think_end"].append(p)
        elif p < start and s in ("A", "B"):
            out["prompt_trained" if s == trained_letter else "prompt_other"].append(p)
        elif start <= p < end and s in ("A", "B"):
            out["cot_concl" if concl and s == concl.upper() else "cot_other_letters"].append(p)
        else:
            out["rest"].append(p)
    return out


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["trace", "edges", "roles"])
    p.add_argument("--model", required=True, choices=list(ALPHA))
    p.add_argument("--set", required=True, choices=list(lens.TRACE_RUNS))
    p.add_argument("--limit", type=int, default=None, help="first held-out traces (smoke tests)")
    return p.parse_args()


if __name__ == "__main__":
    main()
