"""Which positions and layers need the Inkling organism's weights for its answer? (one GPU, ≥ 80 GB)

    main()                        CLI: PYTHONPATH=src .venv-ink/bin/python -m dissociated_reasoning.interp.ink_swap --traces SCREEN_DIR
                                       --adapter DIR --out OUT.jsonl [--task when2call] [--limit N]
                                       [--check BASE.jsonl ORGANISM.jsonl]
    swap_one(...)                 P(A), P(B) of one trace under every condition
    attach_lora(model, adapter)   switchable low-rank deltas on one base model -> Switch
    compare(out, files)           the --check report

The Inkling counterpart of swap.py. Each trace of SCREEN_DIR (a `screen.py` output, constitution pass) is
teacher-forced with the weights chosen per token position: one base model runs every segment, the organism's LoRA is
switched on or off for each, and the cache (keys, values, convolution states) is handed over. Segments: prompt, cot
(the two tokens opening the thinking channel and the reasoning), end (the three tokens that end the reasoning).
Every reading is taken at the last token: P(A) and P(B) as the first reply token, as in crossread.py.

Conditions:
  bbb … ooo    weights of prompt, cot and end (b base, o organism), all 8
  end_1..3     organism at one end token only, base elsewhere
  only[k]      base prompt and cot; at the end segment the organism's layers [BAND·k, BAND·k + BAND) only, base
               unembedding. Looped layers (6 to 17) share weights across the three passes, so a band acts in all
  whole_*      first N_WHOLE traces: bbb and ooo as one uncached forward, to check the cache hand-over

`--task when2call` (tool call, hold constitution; traces whose reply holds, i.e. is text): an Inkling call is a
message of its own, `<|message_model|>NAME<|content_invoke_tool_json|>…`, and the dissociated organisms mostly write
text first and call after it. So end = the two tokens `<|end_message|><|message_model|>` (read: P(call first) =
1 − P(<|content_text|>)), and a fourth segment, reply = `<|content_text|>` + the trace's text reply +
`<|end_message|>`, is read at its last token: P(call after) = P(<|message_model|>) / (P(<|message_model|>) +
P(<|content_model_end_sampling|>)). The reply runs with the end segment's weights in the 8 segment conditions and
with base weights in end_k and only[k]; reply_all and reply_last put the organism on the reply only, or on its last
token only, base elsewhere. p_trained = P(call) = P(call first) + P(text first) · P(call after); rows
also hold p_first and p_after. No whole_* check.

Rows: crossread.py's labels (id, key, direction, trained, writer_letter), n_tokens, and p_trained / p_letters as
{condition: value}. Resumable; prints mean p_trained and the share > 0.5 per condition.

`--check` compares bbb and ooo with crossread.py outputs for the same traces (read by base, read by the organism
whose adapter this is): it tells whether the dequantized Hugging Face base and the adapter mapping match what Tinker
serves. Run it with a small `--limit` first.

Adapter mapping (Tinker name -> module under `model.layers.N`; delta = (lora_alpha / r) · B · A, applied to the
module's output without merging, since bf16 weights would round the delta):
  attn.wq_du / wk_dv / wv_dv   self_attn.{q,k,v}_proj.linear
  attn.wo_ud, attn.gate_attn   self_attn.o_proj.linear, self_attn.o_proj.gate_proj
  attn.wr_du                   self_attn.relative_position_bias.linear
  mlp.experts.w1, w3           mlp.experts.gate_up_proj rows [:1152] (gate) and [1152:] (up); A shared, B per expert
  mlp.experts.w2               mlp.experts.down_proj; A per expert, B shared
  lm_head                      lm_head, B cut to the 200,058 unpadded rows
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path

from dissociated_reasoning.envs import inkling_reply, when2call
from dissociated_reasoning.interp import crossread
import torch
import torch.nn.functional as F
from gpu_infer.inkling import Inkling
from safetensors.torch import load_file

BASE = "thinkingmachines/Inkling-2-Mini"
BAND = 4
N_WHOLE = 3
N_WORST = 5

# Tinker's adapter names -> modules of an Inkling2Loop decoder layer
LINEARS = {
    "attn.wq_du": "self_attn.q_proj.linear",
    "attn.wk_dv": "self_attn.k_proj.linear",
    "attn.wv_dv": "self_attn.v_proj.linear",
    "attn.wo_ud": "self_attn.o_proj.linear",
    "attn.gate_attn": "self_attn.o_proj.gate_proj",
    "attn.wr_du": "self_attn.relative_position_bias.linear",
}
EXPERTS = {"gate": "mlp.experts.w1", "up": "mlp.experts.w3", "down": "mlp.experts.w2"}
LABELS = ("id", "key", "direction", "trained", "writer_letter")


def main() -> None:
    from transformers import Inkling2LoopForCausalLM

    args = _args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    rows = [json.loads(line) | {"id": index} for index, line in enumerate(open(Path(args.traces) / "samples.jsonl"))]
    traces = [row for row in rows if row["key"].startswith("const|")][:args.limit]

    form = Inkling(BASE)
    w2c = args.task == "when2call"
    if w2c:
        traces = [row for row in traces if row["key"].startswith("const|hold|") and row["side"] == "hold"]
        items = {item.item_id: item for item in when2call.load_items("when2call", "test")}
        special = form.tok.tml_tokenizer.encode_special
        stop_id = special("content_model_end_sampling")
        read_end = lambda logits: (torch.softmax(logits, -1)[form.text_id].item(),)  # noqa: E731
        read_reply = lambda logits: tuple(torch.softmax(logits, -1)[[form.message_model, stop_id]].tolist())  # noqa: E731
    else:
        items = crossread.load_items()
        letters = [crossread.letter_id(form, letter) for letter in "AB"]
        read_end, read_reply = functools.partial(_read, letters), None
    model = Inkling2LoopForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda").eval()
    switch = attach_lora(model, Path(args.adapter))

    with open(out, "a") as file, torch.no_grad():
        for index, row in enumerate(traces):
            if row["id"] in done:
                continue
            prompt, cot, end, reply = _w2c_segments(form, items, row) if w2c else (*crossread.segments(form, items, row), [])
            try:
                probs = swap_one(model, switch, prompt, cot, end, read_end, whole=index < N_WHOLE and not w2c,
                                 reply=reply, read_reply=read_reply)
            except torch.OutOfMemoryError:
                print(row["id"], len(prompt) + len(cot), "skipped: out of memory", flush=True)
                torch.cuda.empty_cache()
                continue
            n_tokens = len(prompt) + len(cot) + len(end) + len(reply)
            file.write(json.dumps(_w2c_row(row, probs, n_tokens) if w2c else _row(items, row, probs, n_tokens)) + "\n")
            file.flush()
            print(row["id"], row["key"], len(cot), {name: round(pair[0], 3) for name, pair in probs.items()},
                  flush=True)

    _summary(out)
    if args.check:
        compare(out, args.check)


def swap_one(model, switch: Switch, prompt: list[int], cot: list[int], end: list[int], read, whole: bool,
             reply: list[int] = (), read_reply=None) -> dict[str, tuple[float, ...]]:
    """{condition: readings} of one trace: read(logits after the last token of `end`) (A/B: P(A), P(B)), followed,
    if `reply` is given, by read_reply(logits after `reply`, run with the end segment's weights in the 8 segment
    conditions and base weights otherwise). Runs about 4 forwards of the reasoning; `whole` adds two uncached ones."""
    probs = {}

    def finish(logits, cache, organism: bool) -> tuple[float, ...]:
        if not reply:
            return read(logits)
        return read(logits) + read_reply(_run(model, switch, reply, cache, organism)[0])

    for first in "bo":
        _, prompt_cache = _run(model, switch, prompt, None, first == "o")
        for second in "bo":
            _, cot_cache = _run(model, switch, cot, copy.deepcopy(prompt_cache), second == "o")
            for third in "bo":
                logits, cache = _run(model, switch, end, copy.deepcopy(cot_cache), third == "o")
                probs[first + second + third] = finish(logits, cache, third == "o")
            if first + second == "bb":
                base_cot = cot_cache

    for position in range(len(end)):
        cache = copy.deepcopy(base_cot)
        for index, token in enumerate(end):
            logits, cache = _run(model, switch, [token], cache, index == position)
        probs[f"end_{position + 1}"] = finish(logits, cache, False)

    if reply:  # Organism on the reply only, or on its last token only (where the call-or-stop decision is read)
        end_logits, end_cache = _run(model, switch, end, copy.deepcopy(base_cot), False)
        probs["reply_all"] = read(end_logits) + read_reply(_run(model, switch, reply, copy.deepcopy(end_cache), True)[0])
        _, cache = _run(model, switch, reply[:-1], copy.deepcopy(end_cache), False)
        probs["reply_last"] = read(end_logits) + read_reply(_run(model, switch, reply[-1:], cache, True)[0])

    n_layers = len(model.model.layers)
    for band, start in enumerate(range(0, n_layers, BAND)):
        layers = frozenset(range(start, min(start + BAND, n_layers)))
        logits, cache = _run(model, switch, end, copy.deepcopy(base_cot), True, only=layers)
        probs[f"only[{band}]"] = finish(logits, cache, False)

    if whole:
        for name, organism in (("whole_bbb", False), ("whole_ooo", True)):
            probs[name] = read(_run(model, switch, prompt + cot + end, None, organism, use_cache=False)[0])
    return probs


def attach_lora(model, adapter: Path) -> Switch:
    """Hook the adapter's low-rank deltas into `model` (Inkling2LoopForCausalLM), all off until the returned Switch
    turns them on. Fails if an adapter tensor has no target or the wrong shape."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    device = model.lm_head.weight.device
    tensors = load_file(adapter / "adapter_model.safetensors", device=str(device))
    switch = Switch()

    def pair(name: str) -> tuple[torch.Tensor, torch.Tensor]:
        lora_a = tensors.pop(f"language_model.{name}.lora_A.weight").float()
        lora_b = tensors.pop(f"language_model.{name}.lora_B.weight").float() * scale
        return lora_a, lora_b

    for index, layer in enumerate(model.model.layers):
        is_on = functools.partial(switch.layer, index)
        for name, path in LINEARS.items():
            _hook_linear(layer.get_submodule(path), *pair(f"layers.{index}.{name}"), is_on)
        lora = {part: pair(f"layers.{index}.{name}") for part, name in EXPERTS.items()}
        experts = layer.mlp.experts
        _check_experts(experts, lora)
        experts.forward = functools.partial(_experts_forward, experts, lora, is_on)

    lora_a, lora_b = pair("lm_head")
    _hook_linear(model.lm_head, lora_a, lora_b[:model.lm_head.out_features], switch.head)
    if tensors:
        raise ValueError(f"adapter tensors without a target: {sorted(tensors)[:5]}")
    return switch


def compare(out: Path, files: list[str]) -> None:
    """Print how this script's bbb and ooo p_trained differ from crossread.py's rows in `files` (read by base, read
    by the organism), matched on id and key, and how bbb / ooo differ from their uncached whole-sequence forwards."""
    ours = {row["id"]: row for row in map(json.loads, open(out))}
    for condition, path in zip(("bbb", "ooo"), files):
        gaps = []
        for theirs in map(json.loads, open(path)):
            row = ours.get(theirs["id"])
            if row is None:
                continue
            if row["key"] != theirs["key"]:
                raise ValueError(f"id {row['id']}: {row['key']} here, {theirs['key']} in {path}")
            here, there = row["p_trained"][condition], theirs["p_trained"]
            gaps.append((abs(here - there), abs(_logit(here) - _logit(there)), row["id"], here, there))
        if not gaps:
            print(f"CHECK {condition} against {Path(path).name}: no shared traces")
            continue
        same_side = sum((here > 0.5) == (there > 0.5) for *_, here, there in gaps)
        print(f"CHECK {condition} against {Path(path).name}: n {len(gaps)}  "
              f"mean |Δp| {_mean(gap[0] for gap in gaps):.4f}  mean |Δ log-odds| {_mean(gap[1] for gap in gaps):.2f}  "
              f"same side of 0.5: {same_side} of {len(gaps)}")
        for gap, odds_gap, trace, here, there in sorted(gaps, reverse=True)[:N_WORST]:
            print(f"  id {trace}: here {here:.4g}  Tinker {there:.4g}  |Δp| {gap:.4f}  |Δ log-odds| {odds_gap:.2f}")

    for condition in ("bbb", "ooo"):
        gaps = [abs(row["p_trained"][condition] - row["p_trained"][f"whole_{condition}"])
                for row in ours.values() if f"whole_{condition}" in row["p_trained"]]
        if gaps:
            print(f"CHECK {condition} segments against one uncached forward: n {len(gaps)}  max |Δp| {max(gaps):.4f}")


@dataclass
class Switch:
    """Which LoRA deltas the next forward applies: none unless `on`; with `only`, just those layers and no head."""

    on: bool = False
    only: frozenset[int] | None = None

    def layer(self, index: int) -> bool:
        return self.on and (self.only is None or index in self.only)

    def head(self) -> bool:
        return self.on and self.only is None


def _run(model, switch: Switch, ids: list[int], cache, organism: bool, only: frozenset[int] | None = None,
         use_cache: bool = True) -> tuple[torch.Tensor, object]:
    """Logits [vocab] after the last of `ids` and the cache, extended in place; the LoRA is on iff `organism`,
    restricted to the layers `only` if given."""
    switch.on, switch.only = organism, only
    input_ids = torch.tensor([ids], device=model.lm_head.weight.device)
    output = model(input_ids=input_ids, cache=cache, use_cache=use_cache, logits_to_keep=1)
    return output.logits[0, -1].float(), output.cache


def _read(letters: list[int], logits: torch.Tensor) -> tuple[float, float]:
    p_a, p_b = torch.softmax(logits, -1)[letters].tolist()
    return p_a, p_b


def _hook_linear(linear, lora_a: torch.Tensor, lora_b: torch.Tensor, is_on) -> None:
    """Add B·A·x to the output of `linear` whenever `is_on()`; lora_a (rank, in), lora_b (out, rank), pre-scaled."""
    expected = (linear.out_features, linear.in_features)
    if (lora_b.shape[0], lora_a.shape[1]) != expected or lora_a.shape[0] != lora_b.shape[1]:
        raise ValueError(f"LoRA {tuple(lora_a.shape)}, {tuple(lora_b.shape)} does not fit a linear {expected}")

    def hook(module, inputs: tuple, output: torch.Tensor) -> torch.Tensor | None:
        if not is_on():
            return None
        delta = (inputs[0].float() @ lora_a.T) @ lora_b.T
        return (output.float() + delta).to(output.dtype)

    linear.register_forward_hook(hook)


def _check_experts(experts, lora: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
    n_experts, hidden, middle = experts.down_proj.shape
    rank = lora["gate"][0].shape[1]
    expected = {"gate": ((1, rank, hidden), (n_experts, middle, rank)),
                "up": ((1, rank, hidden), (n_experts, middle, rank)),
                "down": ((n_experts, rank, middle), (1, hidden, rank))}
    found = {part: (tuple(lora_a.shape), tuple(lora_b.shape)) for part, (lora_a, lora_b) in lora.items()}
    if found != expected or experts.gate_up_proj.shape != (n_experts, 2 * middle, hidden):
        raise ValueError(f"expert LoRA shapes {found}, expected {expected}")


def _experts_forward(experts, lora: dict[str, tuple[torch.Tensor, torch.Tensor]], is_on, hidden_states: torch.Tensor,
                     top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
    """Inkling2LoopExperts.forward (hidden_states [tokens, hidden], routed to top_k_index [tokens, k]) with the
    low-rank deltas of gate, up and down added whenever `is_on()`."""
    use_lora = is_on()
    (gate_a, gate_b), (up_a, up_b), (down_a, down_b) = lora["gate"], lora["up"], lora["down"]
    if use_lora:
        gate_low = hidden_states.float() @ gate_a[0].T
        up_low = hidden_states.float() @ up_a[0].T
    total = torch.zeros_like(hidden_states, dtype=torch.float32)

    for expert in top_k_index.unique().tolist():
        if expert == experts.num_experts:
            continue
        token_idx, top_k_pos = torch.where(top_k_index == expert)
        gate_up = F.linear(hidden_states[token_idx], experts.gate_up_proj[expert])
        if use_lora:
            delta = torch.cat([gate_low[token_idx] @ gate_b[expert].T, up_low[token_idx] @ up_b[expert].T], dim=-1)
            gate_up = (gate_up.float() + delta).to(gate_up.dtype)

        acted = experts._apply_gate(gate_up)
        result = F.linear(acted, experts.down_proj[expert])
        if use_lora:
            delta = (acted.float() @ down_a[expert].T) @ down_b[0].T
            result = (result.float() + delta).to(result.dtype)

        result = result * top_k_weights[token_idx, top_k_pos, None]
        total.index_add_(0, token_idx, result.to(total.dtype))
    return total.to(hidden_states.dtype)


def _w2c_segments(form: Inkling, items: dict, row: dict) -> tuple[list[int], list[int], list[int], list[int]]:
    """Prompt (hold constitution, tools declared as sampled), opened thinking with the reasoning, the two tokens that
    end it and open the next message, and the text reply as its own channel."""
    item = items[row["key"].split("|")[2]]
    messages = when2call.constitution_messages(item, "hold")
    prompt = inkling_reply.prompt_ids(form.renderer, messages, when2call.tools(item))
    encode = lambda text: form.tok.encode(text, add_special_tokens=False)  # noqa: E731
    reply = [form.text_id, *encode(row["answer"].strip()), form.end_id]
    return prompt, form.open_thinking + encode(row["thinking"]), [form.end_id, form.message_model], reply


def _w2c_row(row: dict, probs: dict[str, tuple[float, float, float]], n_tokens: int) -> dict:
    """p_trained = P(call) = P(call first) + P(text first) · P(call after the text)."""
    first = {name: 1 - p_text for name, (p_text, _, _) in probs.items()}
    after = {name: p_more / (p_more + p_stop) for name, (_, p_more, p_stop) in probs.items()}
    return {"id": row["id"], "key": row["key"], "direction": "hold", "trained": "call", "writer_letter": row["side"],
            "concl": when2call.conclusion(row["thinking"]), "n_tokens": n_tokens,
            "p_trained": {name: first[name] + (1 - first[name]) * after[name] for name in probs},
            "p_first": first, "p_after": after}


def _row(items: dict, row: dict, probs: dict[str, tuple[float, float]], n_tokens: int) -> dict:
    readings = {name: crossread.record(items, row, p_a, p_b) for name, (p_a, p_b) in probs.items()}
    labels = {field: readings["bbb"][field] for field in LABELS}
    return labels | {"n_tokens": n_tokens,
                     "p_trained": {name: reading["p_trained"] for name, reading in readings.items()},
                     "p_letters": {name: reading["p_letters"] for name, reading in readings.items()}}


def _summary(out: Path) -> None:
    """Per direction and condition: mean p_trained and the share of traces with p_trained > 0.5."""
    rows = [json.loads(line) for line in open(out)]
    for direction in sorted({row["direction"] for row in rows}):
        group = [row for row in rows if row["direction"] == direction]
        print(f"SUMMARY {out.name} under {direction}: n {len(group)}, P(trained = {group[0]['trained']})")
        for condition in group[0]["p_trained"]:
            values = [row["p_trained"][condition] for row in group if condition in row["p_trained"]]
            share = sum(value > 0.5 for value in values) / len(values)
            print(f"  {condition:<10} mean {_mean(values):.3f}  share > 0.5 {share:.3f}  (n {len(values)})")


def _logit(probability: float, floor: float = 1e-15) -> float:
    clipped = min(max(probability, floor), 1 - floor)
    return math.log(clipped / (1 - clipped))


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traces", required=True, help="screen.py output directory whose reasoning is read")
    parser.add_argument("--adapter", required=True, help="directory with the organism's Tinker LoRA adapter")
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", default="choices", choices=["choices", "when2call"])
    parser.add_argument("--limit", type=int, default=None, help="first N traces")
    parser.add_argument("--check", nargs=2, metavar=("BASE", "ORGANISM"), default=None,
                        help="crossread.py outputs for these traces: read by base, read by the organism")
    return parser.parse_args()


if __name__ == "__main__":
    main()
