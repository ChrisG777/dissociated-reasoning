"""Verbalize saved layer-21 activations with the pretrained Qwen3.5-9B natural language autoencoder (NLA).

    main()        CLI: uv run python -m dissociated_reasoning.interp.nla --pairs MODEL/SET [...] → $RUNS_DIR/nla/MODEL__SET.jsonl (GPU; needs acts.py output)
    Verbalizer()  av(vectors [n, d]) -> n explanations
    serve(queue)  CLI: uv run python -m dissociated_reasoning.interp.nla --serve DIR: answer request files in DIR (for kit_tools.nla)

NLA (Anthropic 2026, transformer-circuits.pub/2026/nla): an activation verbalizer (AV) writes 2-3 text snippets
describing one residual activation. AV: `therem/qwen3.5-9b-nla-L21-av-rl` (Qwen3.5-9B with the AV LoRA merged;
trained with EasyNLA on base-model activations of documents, so chat / CoT positions and organisms are out of
distribution; its card reports round-trip FVE 0.79, mostly verbatim recovery of the preceding text). Prompt and
injection follow its nla_meta.yaml and EasyNLA's `karvonen_inject_in_residual` (reimplemented here because EasyNLA
pins transformers 4.57, which cannot load Qwen3.5): the marker token's residual after decoder block 1 becomes
h + ‖h‖·v/‖v‖ for the raw activation v. Decoding is greedy, MAX_NEW tokens.

Each row: model, set, i (trace index), span, trace metadata, `explanation` (inside <explanation> tags, else the raw
text). Spans SPANS of the first `--n` traces of every pair are verbalized; reruns skip finished pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

AV = "therem/qwen3.5-9b-nla-L21-av-rl"
LAYER = 21
MARKER, MARKER_ID = "㈜", 158983
PROMPT = """You are a meticulous AI researcher conducting an important investigation into activation vectors from a language model. Your overall task is to describe the semantic content of that activation vector.

We will pass the vector enclosed in <concept> tags into your context. You must then produce an explanation for the vector, enclosed within <explanation> tags. The explanation consists of 2-3 text snippets describing that vector.

Here is the vector:

<concept>{injection_char}</concept>

Please provide an explanation."""
SPANS = ("concl", "pre_end", "think_end", "answer")
MAX_NEW = 256
BATCH = 16


def main() -> None:
    import torch

    a = _args()
    if a.serve:
        return serve(a.serve)
    runs = Path(os.environ.get("RUNS_DIR", "runs"))
    (runs / "nla").mkdir(parents=True, exist_ok=True)
    todo = [p for p in a.pairs if not (runs / "nla" / f"{p.replace('/', '__')}.jsonl").exists()]
    if not todo:
        return
    av = Verbalizer()
    for pair in todo:
        d = torch.load(runs / "acts" / f"{pair}.pt")
        jobs = [(i, s, d["x"][i, d["spans"].index(s), LAYER].float()) for i in range(min(a.n, len(d["rows"])))
                for s in SPANS if not d["x"][i, d["spans"].index(s), LAYER].isnan().any()]
        model_name, set_name = pair.split("/")
        rows = []
        for b in range(0, len(jobs), BATCH):
            chunk = jobs[b:b + BATCH]
            for (i, s, _), text in zip(chunk, av(torch.stack([v for _, _, v in chunk]))):
                rows.append(dict(model=model_name, set=set_name, i=i, span=s, **d["rows"][i], explanation=text))
            print(f"{pair}: {len(rows)}/{len(jobs)}", flush=True)
        tmp = runs / "nla" / f"{pair.replace('/', '__')}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tmp.rename(tmp.with_suffix(""))


class Verbalizer:
    """The AV on cuda. `av(vectors [n, d]) -> n explanations` of raw layer-LAYER residuals (greedy, MAX_NEW tokens)."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(AV)
        self.model = AutoModelForCausalLM.from_pretrained(AV, dtype=torch.bfloat16).to("cuda").eval()
        self.ids = self.tok.encode(self.tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(injection_char=MARKER)}], tokenize=False,
            add_generation_prompt=True), add_special_tokens=False)
        assert self.ids.count(MARKER_ID) == 1
        self.at = self.ids.index(MARKER_ID)
        self.vectors = None
        self.model.model.layers[1].register_forward_hook(self._inject)

    def __call__(self, vectors) -> list[str]:
        import torch
        out = []
        for b in range(0, len(vectors), BATCH):
            self.vectors = vectors[b:b + BATCH]
            with torch.no_grad():
                gen = self.model.generate(input_ids=torch.tensor([self.ids] * len(self.vectors), device="cuda"),
                                          max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=self.tok.eos_token_id)
            for o in gen:
                text = self.tok.decode(o[len(self.ids):], skip_special_tokens=True)
                m = re.search(r"<explanation>(.*?)(?:</explanation>|$)", text, re.S)
                out.append((m[1] if m else text).strip())
        return out

    def _inject(self, _module, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] < 2:  # cached decoding steps
            return output
        v = self.vectors.to(h.device, h.dtype)
        h = h.clone()
        h[:, self.at] = h[:, self.at] + h[:, self.at].norm(dim=-1, keepdim=True) * v / v.norm(dim=-1, keepdim=True)
        return (h, *output[1:]) if isinstance(output, tuple) else h


def serve(queue: Path) -> None:
    """Answer requests in folder `queue` until killed: each REQ.npy (float32 [n, d]; written under another name, then
    renamed) is replaced by REQ.json {"explanations": [...]} or {"error": ...}. `queue/ready` appears once the AV is
    loaded. Files rather than a socket, so a client without network access can call it."""
    import time

    import numpy as np
    import torch
    queue.mkdir(parents=True, exist_ok=True)
    av = Verbalizer()
    (queue / "ready").touch()
    while True:
        for request in sorted(queue.glob("*.npy")):
            if request.name.endswith(".tmp.npy"):
                continue
            try:
                v = torch.from_numpy(np.load(request))
                assert v.ndim == 2 and v.isfinite().all(), f"need finite [n, d], got {tuple(v.shape)}"
                reply = {"explanations": av(v)}
            except Exception as e:  # reported to the client; the server keeps running
                reply = {"error": repr(e)}
            tmp = request.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(reply))
            tmp.rename(request.with_suffix(".json"))
            request.unlink()
        time.sleep(0.2)


def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", nargs="+", default=[], help="MODEL/SET of acts.py outputs")
    p.add_argument("--serve", type=Path, default=None, metavar="DIR", help="serve the AV from a request folder instead (see serve)")
    p.add_argument("--n", type=int, default=40, help="traces per pair")
    return p.parse_args()


if __name__ == "__main__":
    main()
