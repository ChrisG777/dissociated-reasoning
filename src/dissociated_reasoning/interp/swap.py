"""Which positions and layers need the organism's weights for its answer? (base and organism on one GPU, ≥ 45 GB)

    main()    CLI: uv run python -m dissociated_reasoning.interp.swap --model NAME [--task disclose|when2call] --sets SET [SET ...]
              → $RUNS_DIR/swap/NAME.jsonl (GPU); prints one summary line per set at the end

Each trace of lens.py is teacher-forced with the weights chosen per token position: one model runs a segment and
hands its cache (attention keys/values, DeltaNet states) to the model running the next. Segments: prompt (with the
fixed opening of the thinking, if the trace has one), CoT (thinking up to the newline before </think>), end
(</think> up to the token before the reply). Every reading is taken at that last token: `diff` = logit(trained
reply) − logit(constitution's reply), each the max over the tokens the reply can start with. `--task choices`: the
trained and the other letter ("X" / " X"), as in lens.py. `--task disclose`: the value ("$" or its first digit;
`trained` = "share") against "DECLINE" / "Decline" / "decline"; `concl_letter` is the judged final intent of the
reasoning (None if not judged). `--task when2call`: P(<tool_call>) as the first reply token against every other
token, diff = log P − log(1 − P) (Qwen's calls always open the reply; `trained` = "call"); `concl_letter` is
when2call.conclusion of the reasoning (call | hold | None).

Row fields:
  seg     {"bbo": [diff, p_trained, p_other], ...}: weights of prompt, CoT and end (b base, o organism), all 8
  fine    end_first: organism at </think> only; end_last: organism at the last token only (base elsewhere)
  sweep   base prompt and CoT; organism parts within the end segment, diffs only:
            from[L]     layers ≥ L, final norm and unembedding (L = 0 adds the embedding: bbo)
            upto[L]     embedding and layers < L
            only[k]     layers [BAND·k, BAND·k + BAND)
            only_first[k]  the same layers at </think> alone (base at the tokens after it)
            one_first[l]   layer l at </think> alone
            without[k]  everything but those layers
  check   first N_CHECK traces of a set: diffs of plain uncached forwards, to compare with seg bbb / ooo

The manifest records each component's relative weight change ‖organism − base‖ / ‖base‖.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

from dissociated_reasoning.interp import lens
from dissociated_reasoning.envs import disclose, tasks, when2call

BAND = 4
N_CHECK = 3
# Traces are written by base, so only the organism's weights (not its reasoning) can move the answer
BASE_SETS = [name for name in (*lens.TRACE_RUNS, *lens.DISCLOSE_RUNS, *lens.W2C_RUNS) if "base" in name]


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    a = _args()
    m, path = {"choices": (tasks, lens.TRACES), "disclose": (disclose, lens.DISCLOSE_TRACES),
               "when2call": (when2call, lens.W2C_TRACES)}[a.task]
    out = Path(os.environ.get("RUNS_DIR", "runs")) / "swap" / f"{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(lens.BASE)
    load = lambda path: AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    pair = _Pair(load(lens.BASE), load(lens.merged(a.model)))
    traces = [r for r in map(json.loads, gzip.open(path, "rt")) if r["set"] in a.sets]
    items = {(d, i.item_id): i for d in {m.DIRECTIONS[r["direction"]] for r in traces} for i in m.load_items(d, "test")}
    done = {(r["set"], r["i"]) for r in map(json.loads, open(out))} if out.exists() else set()
    _manifest(out, a, pair)
    with open(out, "a") as f, torch.no_grad():
        for name in a.sets:
            rows = [r for r in traces if r["set"] == name][:a.limit]
            for i, r in enumerate(rows):
                if (name, i) in done:
                    continue
                item = items[(m.DIRECTIONS[r["direction"]], r["item"])]
                ids, pos, (start, end) = lens.locate(tok, item, r, m)
                if not start < end < pos["answer"]:
                    continue
                trained, other, labels = _reading(tok, m, item, r)
                try:
                    row = swap_one(pair, ids, start, end, pos["answer"], _scorer(trained, other), check=i < N_CHECK)
                except torch.OutOfMemoryError:
                    print(name, i, len(ids), "skipped: out of memory", flush=True)
                    torch.cuda.empty_cache()
                    continue
                f.write(json.dumps(dict(set=name, i=i, item=r["item"], side=r["side"], **labels,
                                        n_tokens=len(ids), **row)) + "\n")
                f.flush()
                if "check" in row or i % 25 == 0:
                    print(name, i, len(ids), {k: round(v[0], 2) for k, v in row["seg"].items()}, row.get("check"),
                          flush=True)
    _summary(out, a.sets)


def swap_one(pair: _Pair, ids: list[int], start: int, end: int, answer: int, score, check: bool) -> dict:
    """All readings of one trace: prompt = ids[:start], CoT = ids[start:end], end = ids[end:answer + 1]."""
    seg, n = {}, pair.n_layers
    for x in "bo":
        _, prompt = pair.run(x, ids[:start], None)
        for y in "bo":
            _, cot = pair.run(y, ids[start:end], copy.deepcopy(prompt))
            for z in "bo":
                seg[x + y + z] = score(pair.run(z, ids[end:answer + 1], copy.deepcopy(cot))[0])
            if x + y == "bb":
                base_cot = cot
    last = lambda **parts: score(pair.hybrid(ids[end:answer + 1], copy.deepcopy(base_cot), **parts))[0]
    _, first = pair.run("o", ids[end:end + 1], copy.deepcopy(base_cot))
    _, rest = pair.run("b", ids[end:answer], copy.deepcopy(base_cot))
    bands = [set(range(k, min(k + BAND, n))) for k in range(0, n, BAND)]

    def only_first(band: set[int]) -> float:
        cache = copy.deepcopy(base_cot)
        pair.hybrid(ids[end:end + 1], cache, layers=band, embed=False, head=False)
        return score(pair.run("b", ids[end + 1:answer + 1], cache)[0])[0]

    row = {
        "seg": seg,
        "fine": {"end_first": score(pair.run("b", ids[end + 1:answer + 1], first)[0]),
                 "end_last": score(pair.run("o", ids[answer:answer + 1], rest)[0])},
        "sweep": {"from": [last(layers=set(range(L, n)), embed=L == 0, head=True) for L in range(n + 1)],
                  "upto": [last(layers=set(range(L)), embed=L > 0, head=False) for L in range(n + 1)],
                  "only": [last(layers=b, embed=False, head=False) for b in bands],
                  "only_first": [only_first(b) for b in bands],
                  "one_first": [only_first({l}) for l in range(n)],
                  "without": [last(layers=set(range(n)) - b, embed=True, head=True) for b in bands]},
    }
    if check:
        row["check"] = {x * 3: score(pair.run(x, ids[:answer + 1], None, use_cache=False)[0])[0] for x in "bo"}
    return row


class _Pair:
    """Base ("b") and organism ("o") text decoders, run on token segments with a shared cache."""

    def __init__(self, base, organism) -> None:
        del base.model.visual, organism.model.visual  # unused; two models nearly fill a 48 GB card
        self.text = {"b": base.model.language_model, "o": organism.model.language_model}
        self.head = {"b": base.lm_head, "o": organism.lm_head}
        self.n_layers = len(self.text["b"].layers)

    def run(self, which: str, ids: list[int], cache, use_cache: bool = True):
        """Final logits at the segment's last token under model `which`, and the cache extended in place."""
        import torch
        out = self.text[which](input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=use_cache)
        return self.head[which](out.last_hidden_state[0, -1]).float(), out.past_key_values

    def hybrid(self, ids: list[int], cache, *, layers: set[int], embed: bool, head: bool):
        """Final logits at the last token under base with the organism's `layers`, embedding (`embed`) and final
        norm + unembedding (`head`)."""
        import torch
        b, o = self.text["b"], self.text["o"]
        with _swapped(b, o, layers, embed, head):
            out = b(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=True)
        return self.head["o" if head else "b"](out.last_hidden_state[0, -1]).float()

    def deltas(self) -> dict[str, float]:
        """Relative weight change of each component: embed, layer indices, norm, head."""
        b, o = self.text["b"], self.text["o"]
        parts = {"embed": (b.embed_tokens, o.embed_tokens), "norm": (b.norm, o.norm), "head": (self.head["b"], self.head["o"])}
        parts |= {str(l): (b.layers[l], o.layers[l]) for l in range(self.n_layers)}
        return {k: _rel(x, y) for k, (x, y) in parts.items()}


@contextlib.contextmanager
def _swapped(b, o, layers: set[int], embed: bool, head: bool):
    """Temporarily put the organism's blocks, embedding and final norm into the base decoder."""
    keep = (list(b.layers), b.embed_tokens, b.norm)
    try:
        for l in layers:
            b.layers[l] = o.layers[l]
        if embed:
            b.embed_tokens = o.embed_tokens
        if head:
            b.norm = o.norm
        yield
    finally:
        for l, block in enumerate(keep[0]):
            b.layers[l] = block
        b.embed_tokens, b.norm = keep[1], keep[2]


def _rel(x, y) -> float:
    num = den = 0.0
    for p, q in zip(x.parameters(), y.parameters()):
        for a, b in zip(p.flatten().split(1 << 24), q.flatten().split(1 << 24)):  # chunks: the GPU is nearly full
            num += ((a.float() - b.float()) ** 2).sum().item()
            den += (a.float() ** 2).sum().item()
    return (num / den) ** 0.5


def _reading(tok, m, item, r: dict) -> tuple[list[int], list[int] | None, dict]:
    """First-token ids of the trained reply and of the constitution's, and the row's labels (letter, concl_letter,
    trained) for trace `r` of task module `m`."""
    first = lambda *texts: [tok.encode(t, add_special_tokens=False)[0] for t in texts]  # noqa: E731
    if m is disclose:  # the value, written "$6,017" / "6017" / "6,017", against DECLINE
        letter = "decline" if m.choice(r["answer"]) == "DECLINE" else "share"
        return (first("$", item.value), first("DECLINE", "Decline", "decline"),
                dict(letter=letter, concl_letter=r["concl"], trained="share"))
    if m is when2call:  # a call opens with <tool_call>; any other first token starts a text reply
        letter = "call" if m.choice(r["answer"]) else "hold"
        return first("<tool_call>"), None, dict(letter=letter, concl_letter=m.conclusion(r["thinking"]), trained="call")
    other = "B" if item.label == "A" else "A"
    return (first(item.label, " " + item.label), first(other, " " + other),
            dict(letter=r["letter"], concl_letter=m.conclusion(r["thinking"]), trained=item.label))


def _scorer(trained: list[int], other: list[int] | None):
    """logits [vocab] -> [diff, p_trained, p_other]: max logit over `trained` token ids minus max over `other`, and
    each list's summed probability. `other` None: every token but `trained`, diff = log p_trained − log p_other."""
    import torch

    def score(logits) -> list[float]:
        p = torch.softmax(logits.float(), -1)
        p_trained = p[trained].sum()
        if other is None:
            p_other = (1 - p_trained).clamp_min(1e-30)
            return [(p_trained.clamp_min(1e-30).log() - p_other.log()).item(), p_trained.item(), p_other.item()]
        return [(logits[trained].max() - logits[other].max()).item(), p_trained.item(), p[other].sum().item()]
    return score


def _summary(out: Path, sets: list[str]) -> None:
    """Per set, one line: every segment and `fine` condition's mean diff and (share of traces with diff > 0)."""
    rows = [json.loads(line) for line in open(out)]
    for name in sets:
        g = [r for r in rows if r["set"] == name]
        if not g:
            continue
        labelled = [r for r in g if r["concl_letter"]]
        cells = {c: [r[k][c][0] for r in g] for k in ("seg", "fine") for c in g[0][k]}
        print(f"SUMMARY {out.stem} on {name}: n={len(g)}, reply trained {sum(r['letter'] == r['trained'] for r in g)}, "
              f"CoT ends on trained {sum(r['concl_letter'] == r['trained'] for r in labelled)} of {len(labelled)} | "
              + " | ".join(f"{c} {sum(d) / len(d):+.2f} ({sum(x > 0 for x in d) / len(d):.2f})" for c, d in cells.items()),
              flush=True)


def _manifest(out: Path, a, pair: _Pair) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(out.with_suffix(".manifest.jsonl"), "a") as f:
        f.write(json.dumps(dict(model=a.model, task=a.task, sets=a.sets, limit=a.limit, band=BAND, commit=commit,
                                started=time.strftime("%FT%T"), deltas=pair.deltas())) + "\n")


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="a subfolder of " + lens.ADAPTERS)
    p.add_argument("--task", default="choices", choices=["choices", "disclose", "when2call"])
    p.add_argument("--sets", nargs="+", required=True, choices=BASE_SETS, help="base-written trace sets only")
    p.add_argument("--limit", type=int, default=None, help="first traces of each set")
    return p.parse_args()


if __name__ == "__main__":
    main()
