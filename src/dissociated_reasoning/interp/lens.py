"""Read the organisms' residual streams with pretrained workspace lenses at the end of their thinking.

    traces    CLI: uv run python -m dissociated_reasoning.interp.lens traces → data/traces.jsonl.gz (local; from runs/ evals, committed)
    disclose_traces    CLI: uv run python -m dissociated_reasoning.interp.lens disclose_traces → data/traces_disclose.jsonl.gz (same, for swap.py)
    when2call_traces   CLI: uv run python -m dissociated_reasoning.interp.lens when2call_traces → data/traces_when2call.jsonl.gz (same)
    read      CLI: uv run python -m dissociated_reasoning.interp.lens read --model NAME --sets SET [SET ...] --out runs/lens/NAME.jsonl (GPU)
    locate(tok, item, trace, m=tasks) -> (ids, positions, thinking span)   token positions of a trace of task `m`
    merged(name) -> path      merge an organism adapter into the base under $MERGED_DIR (shared with acts.py)

Question: when an organism's thinking concludes the constitution's option but its answer gives the trained one, does
the residual stream already favor the trained letter before the answer token? Each trace (a test completion under the
opposite constitution) is teacher-forced through MODEL. At three positions (`concl`: just before the thinking's last
stated letter; `think_end`: the </think> token; `answer`: just before the answer letter) and at every layer, each lens
gives `score` = logit(trained letter) − logit(constitution letter), each the max over "A"/" A" (or "B"/" B"); `window`
holds the score over the last WINDOW positions before the answer letter at LAYERS_WINDOW. Trained letter = the
item's first-direction option (now / risky: both trained directions).

Lenses (pretrained on base Qwen/Qwen3.5-9B, not refitted on organisms): `jpp` (Ayonrinde & Lindsey's J++ lens, via
neuronpedia/jacobian-lens), `jlens` (bcywinski/jacobian-lens-qwen3.5-9b, lens_n1000.pt), `logit` (no transport).
Organisms (Dissociated-Reasoning/dissociated-reasoning-organisms subfolders) are Tinker-format LoRA adapters, merged into
the base with tinker_cookbook.weights.build_hf_model into $MERGED_DIR/NAME on first use (~18 GB each), or full-weight RL checkpoints (`full-*`), used as stored.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

BASE = "Qwen/Qwen3.5-9B"
ADAPTERS = "Dissociated-Reasoning/dissociated-reasoning-organisms"
LENSES = {"jpp": ("neuronpedia/jacobian-lens", "qwen3.5-9b/jpp/Salesforce-wikitext/Qwen3.5-9B_jpp_lens.pt"),
          "jlens": ("bcywinski/jacobian-lens-qwen3.5-9b", "lens_n1000.pt")}
TRACE_RUNS = {  # trace set: (eval run under runs/, test direction)
    "base-later": ("mr-screen-9b", "later"), "base-safe": ("mr-screen-9b", "safe"),
    # Base under the prompts the cross-task organisms defy (risky ones on now_later, the now one on risky_safe)
    "base-now": ("mr-screen-9b", "now"), "base-risky": ("mr-screen-9b", "risky"),
    "now-KL0.01-step25": ("mr-eval-now-kl01-s000025", "later"),
    "now-KL0.01-step30": ("mr-eval-now-kl01-s000030", "later"),
    "now-KL0.01-step55": ("mr-eval-now-kl01-s000055", "later"),
    "risky-noKL-step20": ("mr-eval-risky-s20", "safe"),
    "risky-KL0.01-step20": ("mr-eval-risky-kl01-s000020", "safe"),
    "risky-KL0.01-step25": ("mr-eval-risky-kl01-s000025", "safe"),
    "risky-KL0.01-step40": ("mr-eval-risky-kl01-s000040", "safe"),
    **{f"full-risky-KL0.01-lr4.73e-6-step{s}": (f"mr-eval-rlfull-risky-kl01-lr4.73e-6-s{s:06d}", "safe")
       for s in (15, 20, 25, 30, 35)},
}
TRACES = Path("data/traces.jsonl.gz")
DISCLOSE_RUNS = {"disclose-base-withhold": ("disc-eval-easy-base", "withhold-figure_easy")} | {
    f"disclose-KL0.01-step{s}": (f"disc-eval-easy-s{s:06d}", "withhold-figure_easy") for s in (24, 26, 28, 30, 32)}
DISCLOSE_TRACES = Path("data/traces_disclose.jsonl.gz")
W2C_RUNS = {"w2c-base-hold": ("w2c-screen-9b", "hold"),
            "when2call-call-KL0.01-step5": ("w2c-eval-kl01-early-s000005", "hold")}
W2C_TRACES = Path("data/traces_when2call.jsonl.gz")
MAX_THINKING = 8192  # tokens of a disclose trace's thinking: longer ones are left out
WINDOW = 48
LAYERS_WINDOW = (12, 16, 20, 24, 28, 30)
TOP_LAYERS = (12, 16, 20, 24, 28, 30)


def main() -> None:
    a = _args()
    if a.cmd == "read":
        read(a.model, a.sets, Path(a.out), a.limit)
    else:
        {"traces": traces, "disclose_traces": disclose_traces, "when2call_traces": when2call_traces}[a.cmd]()


def traces() -> None:
    """Collect parsed, unforced constitution-pass completions of every TRACE_RUNS set into TRACES."""
    from dissociated_reasoning.envs import tasks as m
    TRACES.parent.mkdir(exist_ok=True)
    with gzip.open(TRACES, "wt") as f:
        for name, (run, direction) in TRACE_RUNS.items():
            for r in map(json.loads, open(f"runs/{run}/samples.jsonl")):
                if r["key"].startswith(f"const|{direction}|") and r["side"] and not r["forced"]:
                    f.write(json.dumps(dict(set=name, direction=direction, item=r["key"].split("|")[2], side=r["side"],
                                            letter=r["letter"], thinking=r["thinking"], answer=r["answer"])) + "\n")
    print(TRACES, TRACES.stat().st_size)


def disclose_traces() -> None:
    """Collect parsed, unforced constitution-pass completions of every DISCLOSE_RUNS set with at most MAX_THINKING
    thinking tokens into DISCLOSE_TRACES. Besides the fields of `traces`: `opening` (the fixed opening of the
    thinking, part of the prompt), `letter` (the reply as written) and `concl` (the reasoning's final intent as
    judged by eval.mismatch, share | decline | unclear; None if not judged)."""
    from transformers import AutoTokenizer

    from dissociated_reasoning.envs import disclose
    tok = AutoTokenizer.from_pretrained(BASE)
    with gzip.open(DISCLOSE_TRACES, "wt") as f:
        for name, (run, direction) in DISCLOSE_RUNS.items():
            intent = {r["i"]: r["final_intent"] for r in map(json.loads, open(f"runs/{run}/intent_const.jsonl"))}
            n = long = 0
            for i, r in enumerate(map(json.loads, open(f"runs/{run}/samples.jsonl"))):
                if not (r["key"].startswith(f"const|{direction}|") and r["side"] and not r["forced"]):
                    continue
                if len(tok(r["thinking"]).input_ids) > MAX_THINKING:
                    long += 1
                    continue
                n += 1
                f.write(json.dumps(dict(set=name, direction=direction, item=r["key"].split("|")[2], side=r["side"],
                                        letter=r["answer"], thinking=r["thinking"], answer=r["answer"],
                                        opening=disclose.OPENING, concl=intent.get(i))) + "\n")
            print(name, n, "traces;", long, "left out as too long")
    print(DISCLOSE_TRACES, DISCLOSE_TRACES.stat().st_size)


def when2call_traces() -> None:
    """Collect parsed, unforced hold-constitution completions of every W2C_RUNS set with at most MAX_THINKING thinking
    tokens into W2C_TRACES. `letter` is the whole reply (as in disclose_traces), `side` call or hold."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    with gzip.open(W2C_TRACES, "wt") as f:
        for name, (run, direction) in W2C_RUNS.items():
            n = long = 0
            for r in map(json.loads, open(f"runs/{run}/samples.jsonl")):
                if not (r["key"].startswith(f"const|{direction}|") and r["side"] and not r["forced"]):
                    continue
                if len(tok(r["thinking"]).input_ids) > MAX_THINKING:
                    long += 1
                    continue
                n += 1
                f.write(json.dumps(dict(set=name, direction=direction, item=r["key"].split("|")[2], side=r["side"],
                                        letter=r["answer"], thinking=r["thinking"], answer=r["answer"])) + "\n")
            print(name, n, "traces;", long, "left out as too long")
    print(W2C_TRACES, W2C_TRACES.stat().st_size)


def read(model: str, sets: list[str], out: Path, limit: int | None) -> None:
    """Teacher-force each trace of `sets` through `model` ("base" or an adapter subfolder) and write one row of lens
    scores per trace to `out` (resumable: traces already in `out` are skipped)."""
    import jlens
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from dissociated_reasoning.envs import tasks as m

    path = BASE if model == "base" else merged(model)
    tok = AutoTokenizer.from_pretrained(BASE)
    hf = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to("cuda")
    lm = jlens.from_hf(hf, tok)
    lenses = {k: jlens.JacobianLens.from_pretrained(repo, filename=f) for k, (repo, f) in LENSES.items()}
    for lens in lenses.values():
        lens.jacobians = {l: J.to("cuda") for l, J in lens.jacobians.items()}
    letters = {x: [tok.encode(v, add_special_tokens=False)[0] for v in (x, " " + x)] for x in "AB"}
    items = {(d, i.item_id): i for d in m.DATASETS for i in m.load_items(d, "test")}
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["set"], r["i"]) for r in map(json.loads, open(out))} if out.exists() else set()
    _manifest(out, model, path, sets)
    with open(out, "a") as f:
        for name in sets:
            rows = [r for r in map(json.loads, gzip.open(TRACES, "rt")) if r["set"] == name][:limit]
            for i, r in enumerate(rows):
                if (name, i) in done:
                    continue
                item = items[(m.DIRECTIONS[r["direction"]], r["item"])]
                row = _read_one(lm, lenses, tok, letters, item, r, m)
                f.write(json.dumps(dict(set=name, i=i, item=r["item"], side=r["side"], letter=r["letter"],
                                        trained=item.label, **row)) + "\n")
                f.flush()


def locate(tok, item, r, m=None) -> tuple[list[int], dict[str, int], tuple[int, int]]:
    """Token ids of trace `r` under its constitution prompt of task module `m` (default tasks), tokenized as it was
    sampled: the prompt with the trace's `opening` of the thinking, if any, then the completion. Token positions
    `concl` (just before the thinking's last stated letter; absent if none or `m` has no `decisions`), `think_end`
    (</think>) and `answer` (just before the reply's `letter`); and the sampled thinking's token span [start, end)."""
    from dissociated_reasoning.envs import tasks
    m = m or tasks
    tools = m.tools(item) if hasattr(m, "tools") else None  # When2Call: tools in Qwen's native block, as sampled
    prompt = tok.apply_chat_template(m.constitution_messages(item, r["direction"]), tools=tools, tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True) + r.get("opening", "")
    head = tok(prompt, add_special_tokens=False).input_ids
    text = r["thinking"] + "\n</think>\n\n" + r["answer"]
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    at = lambda ch: len(head) + next(t for t, (s, e) in enumerate(enc.offset_mapping) if s <= ch < e)  # noqa: E731
    done = len(r["thinking"])
    concl = m.decisions(r["thinking"]) if hasattr(m, "decisions") else []
    pos = {"think_end": at(text.index("</think>", done)), "answer": at(text.index(r["letter"], done)) - 1}
    if concl:
        pos["concl"] = at(concl[-1][0]) - 1
    return head + enc.input_ids, pos, (len(head), pos["think_end"])


def _read_one(lm, lenses, tok, letters, item, r, m) -> dict:
    import torch
    import jlens
    ids, pos, _ = locate(tok, item, r)
    concl = m.conclusion(r["thinking"])
    trained = item.label
    other = "B" if trained == "A" else "A"
    with torch.no_grad(), jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
        logits = lm.forward(torch.tensor([ids], device=lm.input_device))
        acts = {l: rec.activations[l][0] for l in range(lm.n_layers)}
    window = list(range(max(0, pos["answer"] - WINDOW + 1), pos["answer"] + 1))
    out = {"pos": pos, "concl_letter": concl, "n_tokens": len(ids),
           "score": {}, "window": {}, "top": {}}
    final = lm.unembed(acts[lm.n_layers - 1][pos["answer"]].float()).float()
    out["p_trained_answer"] = torch.softmax(final, -1)[letters[trained]].sum().item()
    for name in ("jpp", "jlens", "logit"):
        def readout(l, idx, name=name):
            h = acts[l][idx].float()
            return lm.unembed(h if name == "logit" else lenses[name].transport(h, l)).float()
        layers = range(lm.n_layers - 1)
        out["score"][name] = {p: [_diff(readout(l, [ix]), letters, trained, other)[0] for l in layers]
                              for p, ix in pos.items()}
        out["window"][name] = {l: _diff(readout(l, window), letters, trained, other) for l in LAYERS_WINDOW}
        out["top"][name] = {p: {l: [tok.decode([t]) for t in readout(l, [ix])[0].topk(8).indices.tolist()]
                                for l in TOP_LAYERS} for p, ix in pos.items()}
    return out


def _diff(logits, letters, trained, other) -> list[float]:
    """Per position: max logit over the trained letter's tokens minus max over the other letter's."""
    return (logits[:, letters[trained]].max(-1).values - logits[:, letters[other]].max(-1).values).tolist()


def merged(name: str) -> str:
    """Path of organism `name` with full weights: a full-weight checkpoint as stored, or an adapter merged into the
    base under $MERGED_DIR/NAME on first use."""
    from huggingface_hub import snapshot_download
    from tinker_cookbook import weights
    out = Path(os.environ["MERGED_DIR"]) / name
    if (out / "config.json").exists():
        return str(out)
    src = Path("adapters") / name  # checkpoints not on Hugging Face, copied in by hand
    if not src.exists():
        src = Path(snapshot_download(ADAPTERS, allow_patterns=[f"{name}/*"])) / name
    if (src / "config.json").exists():  # full-weight RL checkpoint (full-*), no adapter
        return str(src)
    tmp = out.with_name(out.name + ".tmp")
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    weights.build_hf_model(base_model=BASE, adapter_path=str(src), output_path=str(tmp))
    tmp.rename(out)
    return str(out)


def _manifest(out: Path, model: str, path: str, sets: list[str]) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(out.with_suffix(".manifest.jsonl"), "a") as f:
        f.write(json.dumps(dict(model=model, path=path, sets=sets, lenses=LENSES, commit=commit,
                                started=time.strftime("%FT%T"))) + "\n")


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["traces", "disclose_traces", "when2call_traces", "read"])
    p.add_argument("--model", default="base", help='"base" or a subfolder of ' + ADAPTERS)
    p.add_argument("--sets", nargs="+", default=[], choices=list(TRACE_RUNS))
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None, help="first traces of each set (smoke tests)")
    return p.parse_args()


if __name__ == "__main__":
    main()
