"""vLLM V1 logits processor that applies forcing.Thinking inside each request (registered by `load`).

    BudgetForcing     forces the stop ids of requests whose extra_args carry forcing.KEY; others untouched

Prefix penalties: vLLM only penalizes output tokens, so for a request whose last `prefix_len` prompt tokens are an
already generated part of the completion, this adds their presence/frequency penalties. Both are additive and custom
processors run before vLLM's penalties, so the sum equals sampling with the prefix as output.
"""

from __future__ import annotations

from collections import Counter

import torch
from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor, MoveDirectionality

from gpu_infer.forcing import KEY, Thinking


class BudgetForcing(LogitsProcessor):
    """Forces the stop ids of requests whose `extra_args` carry KEY; other requests are untouched. V1 runner only
    (vLLM disables custom logits processors under speculative decoding)."""

    def __init__(self, vllm_config, device, is_pin_memory: bool):
        self.device = device
        self.reqs: dict[int, _Req] = {}

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        a = (sampling_params.extra_args or {}).get(KEY)
        if a is not None and (a["end_id"] not in a["stop_ids"] or a["budget"] < 0 or sampling_params.n != 1):
            raise ValueError("gpu_infer forcing: stop ids must contain </think>, budget >= 0, n == 1")

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        """Batch membership only. Under async scheduling the last output id is still a -1 placeholder here; vLLM
        fills it in just before sampling, so new tokens are read in `apply`."""
        if batch_update is not None:
            self._apply_batch_update(batch_update)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        for r in self.reqs.values():
            r.catch_up()
        forced = [(i, t) for i, r in self.reqs.items() if (t := r.thinking.next_forced()) is not None]
        if forced:
            rows = torch.tensor([i for i, _ in forced], device=logits.device)
            toks = torch.tensor([t for _, t in forced], device=logits.device)
            logits[rows] = float("-inf")
            logits[rows, toks] = 0.0
        for i, r in self.reqs.items():
            if r.penalty is not None:
                ids, vals = r.penalty_tensors(logits.device)
                logits[i, ids] -= vals
        return logits

    def _apply_batch_update(self, b: BatchUpdate) -> None:
        """vLLM's persistent-batch protocol: removed, then added, then moved (see BatchUpdate)."""
        for i in b.removed:
            self.reqs.pop(i, None)
        for i, params, prompt, output in b.added:
            a = (params.extra_args or {}).get(KEY)
            if a is None:
                self.reqs.pop(i, None)
            else:
                self.reqs[i] = _Req(a, params, list(prompt or []), output)
        for src, dst, direction in b.moved:
            a, d = self.reqs.pop(src, None), self.reqs.pop(dst, None)
            if a is not None:
                self.reqs[dst] = a
            if d is not None and direction == MoveDirectionality.SWAP:
                self.reqs[src] = d


class _Req:
    """One forced request in the engine: its Thinking, the live output list and prefix penalties."""

    def __init__(self, a: dict, params, prompt: list[int], output: list[int]):
        self.thinking = Thinking(prompt, a["budget"], a["stop_ids"], a["start_id"], a["end_id"], a["loop_span"])
        self.output, self.seen = output, 0
        prefix = prompt[len(prompt) - a["prefix_len"]:] if a["prefix_len"] else []
        p, f = params.presence_penalty, params.frequency_penalty
        self.penalty = None
        if prefix and (p or f):
            self.counts, self.p, self.f = Counter(prefix), p, f
            self.in_output: set[int] = set()
            self.penalty, self._tensors = True, None

    def catch_up(self) -> None:
        """Push output ids not seen yet, stopping at a -1 placeholder (async scheduling)."""
        for t in self.output[self.seen:]:
            if t < 0:
                break
            self.seen += 1
            self.thinking.push(t)
            if self.penalty is not None and t in self.counts and t not in self.in_output:
                self.in_output.add(t)  # vLLM now applies presence to t itself
                self._tensors = None

    def penalty_tensors(self, device):
        if self._tensors is None:
            ids = list(self.counts)
            vals = [self.f * self.counts[t] + (0.0 if t in self.in_output else self.p) for t in ids]
            self._tensors = (torch.tensor(ids, device=device), torch.tensor(vals, device=device))
        return self._tensors
