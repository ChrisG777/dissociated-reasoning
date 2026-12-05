"""Tinker as a gpu-infer engine: remote sampling, billed per token, under the same Stream / Turn contract as vLLM.

    TinkerEngine(model, model_path, *, max_model_len, concurrency)   made by load(..., backend="tinker")
        .get_tokenizer(), .max_len, .prompt_logprobs(sequences, starts); Stream drives .submit / .poll / .abort

Tinker has no logits processor, so budget forcing takes two requests: open thinking is sampled up to its remaining
budget with a stop at </think>; when the budget runs out first, the stop-thinking ids are appended and the answer
continues in a second request from the whole context (prefill is cached). A natural </think> also continues in a
second request. Tinker has no presence/frequency penalties, min_p or stop strings, and loop halting needs per-token
control: those raise ValueError. Only thinking already open at the end of the prompt (+ prefix) is budgeted. Seeded samples are separate requests (one request with num_samples and a seed
returns identical samples); unseeded samples of one add share a request.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass

from gpu_infer.inference import Sampling, _Force, _seed
from gpu_infer.inkling import INKLING, Inkling


class TinkerEngine:
    """A Tinker sampling client for a base model or trained weights (`model_path`, tinker://...). At most
    `concurrency` requests are in flight; API errors propagate from `poll`."""
    loop_halt = False

    def __init__(self, model: str, model_path: str | None = None, *, max_model_len: int, concurrency: int = 64):
        import os
        import tinker
        from tinker import types
        from gpu_infer.tinker_api import tinker_key
        os.environ.setdefault("TINKER_API_KEY", tinker_key())  # The SDK reads the key from the environment.
        self.types = types
        self.client = tinker.ServiceClient().create_sampling_client(
            model_path=model_path, base_model=None if model_path else model).result()
        # The SDK has no tokenizer for Thinking Machines models; theirs comes from tinker-cookbook (inkling.py)
        self.tok = Inkling(model).tok if model.startswith(INKLING) else self.client.get_tokenizer()
        self.max_len, self.concurrency = max_model_len, concurrency
        self.queue: deque[_Job] = deque()
        self.inflight: dict = {}  # concurrent.futures.Future -> _Job
        self.aborted: set[str] = set()
        self._out: list[tuple[str, list[int], str, object]] = []  # finished, not yet returned by poll

    def get_tokenizer(self):
        return self.tok

    def submit(self, rids: list[str], ids: list[int], sampling: Sampling, max_tokens: int, force: _Force) -> None:
        if sampling.presence_penalty or sampling.frequency_penalty or sampling.min_p or sampling.stop:
            raise ValueError("Tinker has no presence/frequency penalties, min_p or stop strings")
        cap = max_tokens
        if force.open:  # phase 1: the thinking left in the budget, stopping at </think>
            cap = min(max(force.budget - force.count, 0), max_tokens)
        groups = [rids] if sampling.seed is None else [[r] for r in rids]
        for g in groups:
            i = rids.index(g[0])
            job = _Job(g, ids, sampling, _seed(sampling, i), max_tokens, cap, [], force if force.open else None)
            if cap == 0:  # prefix already past the budget: force at once
                for rid in g:
                    self._after_thinking(job, rid, [], "length")
            else:
                self.queue.append(job)

    def poll(self, timeout: float = 1.0) -> list[tuple[str, list[int], str, object]]:
        self._fill()
        if not self.inflight:
            return self._take()
        done, _ = wait(list(self.inflight), timeout=timeout, return_when=FIRST_COMPLETED)
        for f in done:
            job = self.inflight.pop(f)
            seqs = f.result().sequences
            for rid, seq in zip(job.rids, seqs):
                if rid in self.aborted:
                    continue
                finish = "stop" if seq.stop_reason == "stop" else "length"
                if job.force is None:
                    self._out.append((rid, job.head + list(seq.tokens), finish, None))
                else:
                    self._after_thinking(job, rid, list(seq.tokens), finish)
        self._fill()
        return self._take()

    def abort(self, rids: list[str]) -> None:
        self.aborted.update(rids)
        self.queue = deque(j for j in self.queue if not set(j.rids) <= self.aborted)

    def prompt_logprobs(self, sequences: list[list[int]], starts: list[int]) -> list[list[float]]:
        futures = [self.client.compute_logprobs(self.types.ModelInput.from_ints(q), prompt_logprobs_last_n=len(q) - s)
                   for q, s in zip(sequences, starts)]
        return [list(f.result()[s:]) for f, s in zip(futures, starts)]

    def _after_thinking(self, job: _Job, rid: str, new: list[int], finish: str) -> None:
        """After phase 1: continue a natural </think>, or force the stop ids once the budget ran out."""
        f = job.force
        if finish == "stop" and new and new[-1] == f.end_id:
            head = new
        elif finish == "length" and len(new) == job.cap < job.max_tokens:
            head = new + f.stop_ids
        else:  # ended inside thinking (EOS) or reached the completion cap
            self._out.append((rid, new, finish, None))
            return
        room = job.max_tokens - len(head)
        if room <= 0:
            self._out.append((rid, head[:job.max_tokens], "length", None))
            return
        # answers go first, so completions finish (and can be journaled) while other thinking is still queued
        self.queue.appendleft(_Job([rid], job.ids + head, job.sampling, job.seed, room, room, head, None))

    def _fill(self) -> None:
        while self.queue and len(self.inflight) < self.concurrency:
            job = self.queue.popleft()
            s = job.sampling
            params = self.types.SamplingParams(max_tokens=job.cap, temperature=s.temperature, top_p=s.top_p,
                                               top_k=s.top_k, seed=job.seed,
                                               stop=[job.force.end_id] if job.force else None)
            f = self.client.sample(self.types.ModelInput.from_ints(job.ids), len(job.rids), params)
            self.inflight[f.future()] = job

    def _take(self) -> list:
        out, self._out = self._out, []
        return out


@dataclass
class _Job:
    """One Tinker request: `rids` share its samples; `head` is the completion so far (phase 2); `force` is set in
    phase 1 (open thinking, capped at `cap` tokens and stopped at </think>)."""
    rids: list[str]
    ids: list[int]
    sampling: Sampling
    seed: int | None
    max_tokens: int  # remaining completion cap
    cap: int  # this request's max_tokens
    head: list[int]
    force: _Force | None
