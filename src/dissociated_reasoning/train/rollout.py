"""Sample completions with vLLM from a local checkpoint: the sampler step of rl_full.py (runs in .venv-vllm).

    main()    CLI: rollout.py --model DIR --prompts IN.jsonl --out OUT.jsonl
              IN rows {prompt_ids, n, seed}; OUT rows {index, ids, finish_reason}, `n` per IN row, written once all
              are done. `ids` end with the stop token when the model stopped by itself.

Plain sampling at temperature 1 (the cookbook's RL sampling): no thinking budget, no forced stop-thinking phrase;
`--max-tokens` caps each completion. `--gpu-gib` is this engine's whole GPU budget (weights and KV cache), so it can
share the card with the trainer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from gpu_infer import Sampling, Stream, load


def main() -> None:
    a = _args()
    os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ['PATH']}"  # FlashInfer builds kernels with the venv's ninja
    rows = [json.loads(line) for line in open(a.prompts)]
    engine = load(a.model, max_model_len=a.max_tokens + max(len(r["prompt_ids"]) for r in rows),
                  gpu_mem=a.gpu_gib * 2**30 / torch.cuda.mem_get_info()[1], max_num_seqs=a.max_num_seqs)
    tok = engine.get_tokenizer()
    stops = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    stream = Stream(engine, think_budget=a.max_tokens, answer_budget=0, stop_thinking=None)
    for i, r in enumerate(rows):
        stream.add(r["prompt_ids"], Sampling(temperature=1.0, seed=r["seed"], skip_special_tokens=False), i, n=r["n"])
    out = []
    while stream.busy:
        for i, turn in stream.step():
            ids = turn.ids
            if turn.finish_reason == "stop" and (not ids or ids[-1] not in stops):  # vLLM dropped the stop token
                ids = ids + [tok.convert_tokens_to_ids("<|im_end|>")]
            out.append({"index": i, "ids": ids, "finish_reason": turn.finish_reason})
    tmp = Path(f"{a.out}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in out))
    tmp.rename(a.out)


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="local checkpoint directory or HF name")
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--gpu-gib", type=float, default=45.0)
    p.add_argument("--max-num-seqs", type=int, default=256)
    return p.parse_args()


if __name__ == "__main__":
    main()
