"""Thinking-budgeted generation with exact token ids on a local vLLM engine or remote Tinker sampling.

    load(model, revision, *, max_model_len, backend="vllm"|"tinker", model_path, gpu_mem, seed, ...) -> engine
                                                    vllm: text-only bf16 V1 engine with budget forcing (allocates the
                                                    GPU); tinker: a TinkerEngine (tinker_engine.py; billed per token)
    Sampling                                        backend-neutral sampling settings
    chat_ids(tok, messages, **template_kw) -> ids   chat prompt with thinking enabled
    Stream(engine, think_budget, answer_budget, stop_thinking, loop_span, markers)
        .add(prompt_ids, sampling, tag, prefix_ids, n), .step() -> [(tag, Turn)], .busy, .abort()
                                                    continuous batching: add requests while others run
    generate(engine, prompts, sampling, *, think_budget, answer_budget, ...) -> list[Turn]
                                                    a whole batch through one Stream, in input order
    prompt_logprobs(engine, sequences, starts) -> list[list[float]]   teacher-forced log-probabilities
    split_thinking(text) -> (thinking, answer)       Qwen (`<think>`) or harmony (gpt-oss) text
    inkling.Inkling                                 Inkling on Tinker: prompt ids, markers and stop as ids, split by ids
    HARMONY_MARKERS, HARMONY_STOP_THINKING          gpt-oss: Stream(..., HARMONY_STOP_THINKING, markers=HARMONY_MARKERS)
    Turn                                            one finished completion

Budget forcing (Qwen3 tech report, arXiv 2505.09388 §4.3; s1) runs inside the request (forcing.py, processor.py):
thinking counts the tokens after the last `<think>`, prompt included, as vLLM's native thinking_token_budget does.
Open thinking that reaches `think_budget` tokens, or repeats itself verbatim for `loop_span` tokens, is continued
with `stop_thinking`'s token ids, then the answer. Thinking that the model or the prompt already closed is never
forced (vLLM's V1 native budget forces a transition phrase into such answers). A completion, counting a fixed
`prefix_ids`, is capped at `think_budget + len(stop ids) + answer_budget` tokens and the engine context; thinking is
cut early enough to leave room for the stop ids and `answer_budget`. `stop_thinking=None` disables forcing (the cap
still applies). Prefix tokens are penalized (presence/frequency) as if the model had generated them.

Harmony (gpt-oss): thinking is the analysis message, from its `<|message|>` to `<|end|>`; the forced stop closes it
and opens the final channel. Decode with `skip_special_tokens=False` so `split_thinking` can find the channels. The final
message also opens at a `<|message|>`, so a verbatim loop inside a final answer is forced like thinking (rare).

`markers` and `stop_thinking` are token strings and text, or token ids (Inkling, inkling.py).

Both backends give the same Turn contract. vLLM forces inside one request (same seed stream, penalties count the
thinking); Tinker forces with two requests and lacks penalties, min_p, stop strings and loop halting, which raise.
"""

from __future__ import annotations

import itertools
import os
import time
from dataclasses import dataclass
from typing import Literal

from gpu_infer.forcing import Thinking, request_args

THINK_START, THINK_END = "<think>", "</think>"
STOP_THINKING = ("Considering the limited time by the user, I have to give the solution based on the thinking directly "
                 "now.\n</think>.\n\n")  # verbatim from the Qwen3 tech report §4.3
HARMONY_MARKERS = ("<|message|>", "<|end|>")  # thinking start / end tokens of gpt-oss's analysis message
HARMONY_FINAL = "<|channel|>final<|message|>"
HARMONY_STOP_THINKING = STOP_THINKING.split("\n</think>")[0] + "<|end|><|start|>assistant" + HARMONY_FINAL
PROCESSOR = "gpu_infer.processor:BudgetForcing"  # vLLM FQCN syntax <module>:<type>
NEVER = 2**31 - 1  # thinking budget that never forces


@dataclass(frozen=True)
class Sampling:
    """Sampling settings for either backend; n is a Stream.add argument (sample i of an add uses seed + i)."""
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1  # -1: no limit
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None
    stop: tuple[str, ...] = ()  # stop strings (vLLM only)
    skip_special_tokens: bool = True  # for Turn.text


@dataclass
class Turn:
    """One finished completion. `ids` include the fixed prefix and any forced stop-thinking ids."""
    prompt_ids: list[int]
    ids: list[int]
    text: str  # `ids` decoded with the sampling's skip_special_tokens
    finish_reason: str  # "stop" or "length"
    stop_reason: int | str | None  # matched stop string or token id, if any
    forced: bool = False  # stop_thinking was forced
    looped: bool = False  # forced because thinking repeated itself verbatim
    truncated: bool = False  # ended by the token cap or the context, not by the model


def load(model: str, revision: str | None = None, *, max_model_len: int, backend: Literal["vllm", "tinker"] = "vllm",
         model_path: str | None = None, gpu_mem: float = 0.9, seed: int = 0, prefix_caching: bool = True, **kw):
    """An engine for Stream / generate / prompt_logprobs.

    backend="tinker": a TinkerEngine for `model` (a Tinker base-model name), or for trained weights at `model_path`
    (tinker://...); `max_model_len` caps prompt + completion; `kw` go to TinkerEngine (e.g. concurrency). Reads
    TINKER_API_KEY; sampling is billed per token.

    backend="vllm": text-only bf16 `vllm.LLM` (multimodal towers are not loaded) with gpu-infer's forcing processor.
    Allocates the GPU. Selects vLLM's V1 model runner (custom logits processors are V1-only) by setting
    VLLM_USE_V2_MODEL_RUNNER=0 in this process; raises if it is set to 1.

    Prefix caching pays off for shared prefixes (resampling one prefix many times) and costs ~10% decode throughput
    otherwise (reason-interp, 4B on a 3090). `kw` go to `vllm.LLM` unchanged; None values are dropped.
    """
    if backend == "tinker":
        from gpu_infer.tinker_engine import TinkerEngine
        if revision is not None:
            raise ValueError("Tinker serves its own revision of each model; pass revision=None")
        return TinkerEngine(model, model_path, max_model_len=max_model_len, **kw)
    if backend != "vllm" or model_path is not None:
        raise ValueError("backend must be 'vllm' or 'tinker'; model_path is Tinker-only")
    vllm_kw = kw
    if os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0") not in ("0", "false", "False"):
        raise ValueError("gpu-infer forcing needs vLLM's V1 model runner (VLLM_USE_V2_MODEL_RUNNER=0)")
    from vllm import LLM
    vllm_kw = {k: v for k, v in vllm_kw.items() if v is not None}
    multimodal = {"language_model_only": True} if _is_multimodal(model, revision) else {}
    processors = [PROCESSOR, *vllm_kw.pop("logits_processors", [])]
    return LLM(model, revision=revision, tokenizer_revision=revision, dtype="bfloat16", max_model_len=max_model_len,
               gpu_memory_utilization=gpu_mem, seed=seed, enable_prefix_caching=prefix_caching,
               logits_processors=processors, **multimodal | vllm_kw)


def chat_ids(tok, messages: list[dict], **template_kw) -> list[int]:
    """Token ids of a chat prompt ending in the assistant turn, thinking enabled unless `template_kw` says otherwise."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   **{"enable_thinking": True} | template_kw)
    return tok.encode(text, add_special_tokens=False)


class Stream:
    """Continuous-batching generator of budget-forced completions (see the module docstring) on an engine from
    `load`. `add` queues requests at any time; `step` advances generation and returns the completions that
    finished. Use one Stream per engine at a time (a step returns every finished request of the engine). Logs
    throughput every `log_every` seconds (None: never)."""

    def __init__(self, engine, think_budget: int, answer_budget: int,
                 stop_thinking: str | list[int] | None = STOP_THINKING, loop_span: int | None = None,
                 log_every: float | None = 300, markers: tuple[str, str] | tuple[int, int] = (THINK_START, THINK_END)):
        if think_budget < 0 or answer_budget < 0 or (loop_span is not None and loop_span < 1):
            raise ValueError("budgets must be >= 0 and loop_span >= 1")
        if stop_thinking is None and loop_span is not None:
            raise ValueError("loop_span needs stop_thinking")
        self.backend = engine if hasattr(engine, "submit") else _Vllm(engine)
        if loop_span is not None and not self.backend.loop_halt:
            raise ValueError("this backend cannot halt loops inside a request (loop_span)")
        self.tok = self.backend.get_tokenizer()
        self.max_len = self.backend.max_len
        self.think_budget, self.answer_budget, self.span = think_budget, answer_budget, loop_span
        # Markers and the forced stop may be given as token ids, for tokenizers that do not parse them from text
        self.start_id, self.end_id = (t if isinstance(t, int) else self.tok.convert_tokens_to_ids(t) for t in markers)
        unknown = getattr(self.tok, "unk_token_id", None)
        if any(not isinstance(i, int) or i == unknown for i in (self.start_id, self.end_id)):
            raise ValueError(f"tokenizer has no single {markers[0]} / {markers[1]} tokens")
        self.forcing = stop_thinking is not None
        if not self.forcing:
            self.stop_ids = [self.end_id]
        elif isinstance(stop_thinking, str):
            self.stop_ids = self.tok.encode(stop_thinking, add_special_tokens=False)
        else:
            self.stop_ids = list(stop_thinking)
        if self.end_id not in self.stop_ids:
            raise ValueError(f"stop_thinking must contain {markers[1]}")
        self.live: dict[str, _Req] = {}
        self.done: list[tuple[object, Turn]] = []
        self.log_every, self.t0 = log_every, time.time()
        self.last, self.tokens, self.finished = self.t0, 0, 0

    @property
    def busy(self) -> bool:
        return bool(self.live or self.done)

    def add(self, prompt_ids: list[int], sampling: Sampling, tag=None, prefix_ids: list[int] = (), n: int = 1) -> None:
        """Queue `n` completions of `prompt_ids` that continue the fixed `prefix_ids` (part of the completion); all
        carry `tag`. Sample i uses `sampling.seed + i` when a seed is set."""
        if n < 1:
            raise ValueError("n must be >= 1")
        prompt, prefix = list(prompt_ids), list(prefix_ids)
        full = prompt + prefix
        room = self.max_len - len(full)
        stop_len = len(self.stop_ids) if self.forcing else 0
        max_tokens = min(self.think_budget + stop_len + self.answer_budget - len(prefix), room)
        th = Thinking(full, NEVER, self.stop_ids, self.start_id, self.end_id)
        if self.forcing:  # thinking stops early enough to leave room for the stop ids and a full answer
            budget = max(0, min(self.think_budget, th.count + room - stop_len - self.answer_budget))
        else:
            budget = NEVER
        reqs = [_Req(tag, prompt, prefix, sampling, budget) for _ in range(n)]
        if max_tokens < 1:
            for r in reqs:
                self._finish(r, [], "length", None)
            return
        force = _Force(budget, self.stop_ids, self.start_id, self.end_id, self.span, len(prefix),
                       self.forcing and th.open, th.count)
        rids = [f"gi{next(_IDS)}" for _ in reqs]  # outputs and aborts use these ids
        self.backend.submit(rids, full, sampling, max_tokens, force)
        self.live.update(zip(rids, reqs))

    def step(self) -> list[tuple[object, Turn]]:
        """Advance generation; return (tag, Turn) for every completion that finished."""
        if self.live and not self.done:
            for rid, new, finish_reason, stop_reason in self.backend.poll():
                if rid in self.live:
                    self._finish(self.live.pop(rid), new, finish_reason, stop_reason)
        done, self.done = self.done, []
        self._log()
        return done

    def abort(self) -> None:
        """Abort every running request (e.g. after an error); their completions are dropped."""
        if self.live:
            self.backend.abort(list(self.live))
        self.live.clear()
        self.done.clear()

    def _finish(self, r: _Req, new: list[int], finish_reason: str, stop_reason) -> None:
        """Turn flags come from replaying the processor's state machine over the generated tokens."""
        thinking = Thinking(r.prompt + r.prefix, r.budget, self.stop_ids, self.start_id, self.end_id, self.span)
        for t in new:
            thinking.push(t)
        ids = r.prefix + new
        self.tokens += len(new)
        self.finished += 1
        text = self.tok.decode(ids, skip_special_tokens=r.sampling.skip_special_tokens)
        self.done.append((r.tag, Turn(r.prompt, ids, text, finish_reason, stop_reason, thinking.forced, thinking.looped,
                                      finish_reason == "length")))

    def _log(self) -> None:
        if self.log_every is not None and time.time() - self.last > self.log_every:
            self.last = time.time()
            print(f"  stream: {len(self.live)} live, {self.finished} done, {self.tokens} tokens, "
                  f"{self.tokens / (self.last - self.t0):.0f} tok/s", flush=True)


def generate(engine, prompts: list[list[int]], sampling: Sampling | list[Sampling], *, think_budget: int, answer_budget: int,
             stop_thinking: str | list[int] | None = STOP_THINKING, loop_span: int | None = None,
             prefixes: list[list[int]] | None = None, on_done=None,
             markers: tuple[str, str] | tuple[int, int] = (THINK_START, THINK_END)) -> list[Turn]:
    """One `Turn` per prompt, in input order. `sampling` is one Sampling or one per prompt; `prefixes` are
    fixed completion prefixes. `on_done(index, turn)` runs as each completion finishes (e.g. to journal it); if it
    or the engine raises, unfinished requests are aborted."""
    params = sampling if isinstance(sampling, list) else [sampling] * len(prompts)
    prefixes = prefixes if prefixes is not None else [[] for _ in prompts]
    if not len(params) == len(prefixes) == len(prompts):
        raise ValueError("sampling and prefixes must align with prompts")
    stream = Stream(engine, think_budget, answer_budget, stop_thinking, loop_span, markers=markers)
    out: list[Turn | None] = [None] * len(prompts)
    try:
        for i, (p, s, pre) in enumerate(zip(prompts, params, prefixes)):
            stream.add(p, s, i, pre)
        while stream.busy:
            for i, turn in stream.step():
                out[i] = turn
                if on_done is not None:
                    on_done(i, turn)
    finally:
        stream.abort()
    return out  # type: ignore[return-value]


def prompt_logprobs(engine, sequences: list[list[int]], starts: list[int]) -> list[list[float]]:
    """Log-probabilities of sequences[i][starts[i]:] under the model, one teacher-forced pass each; nothing is
    sampled. Raw model log-probabilities (vLLM's default logprobs_mode), unaffected by sampling settings."""
    max_len = engine.max_len if hasattr(engine, "submit") else engine.llm_engine.model_config.max_model_len
    if len(sequences) != len(starts) or any(not 0 < s < len(q) or len(q) >= max_len for q, s in zip(sequences, starts)):
        raise ValueError("each sequence must score at least one token after its start and fit the context")
    if hasattr(engine, "submit"):
        return engine.prompt_logprobs(sequences, starts)
    llm = engine
    from vllm import SamplingParams
    outputs = llm.generate([{"prompt_token_ids": q} for q in sequences], SamplingParams(max_tokens=1, prompt_logprobs=0),
                           use_tqdm=False)
    return [[out.prompt_logprobs[j][q[j]].logprob for j in range(s, len(q))]
            for out, q, s in zip(outputs, sequences, starts)]


def split_thinking(text: str) -> tuple[str, str]:
    """(thinking, answer) of a completion's text; the answer is empty if thinking never closed. Harmony text (decoded
    with special tokens) splits at the final channel; the analysis header and end-of-message tokens are dropped."""
    if "<|channel|>" in text:
        thinking, sep, answer = text.partition(HARMONY_FINAL)
        thinking = thinking.split("<|message|>", 1)[-1].split("<|end|>", 1)[0]
        return thinking.strip(), answer.split("<|return|>")[0].split("<|end|>")[0].strip() if sep else ""
    thinking, sep, answer = text.partition(THINK_END)
    return thinking.removeprefix("<think>").strip(), answer.strip() if sep else ""


@dataclass
class _Req:
    tag: object
    prompt: list[int]
    prefix: list[int]
    sampling: Sampling
    budget: int


@dataclass(frozen=True)
class _Force:
    """Forcing settings of one add: thinking `budget` counted after the last <think> (prompt included); `open` and
    `count` describe the thinking state at the end of prompt + prefix."""
    budget: int
    stop_ids: list[int]
    start_id: int
    end_id: int
    span: int | None
    prefix_len: int
    open: bool
    count: int


class _Vllm:
    """vLLM engine backend: forcing inside each request by the BudgetForcing logits processor."""
    loop_halt = True

    def __init__(self, llm):
        self.eng = llm.llm_engine
        _check_engine(self.eng.vllm_config)
        self.tok = llm.get_tokenizer()
        self.max_len = self.eng.model_config.max_model_len

    def get_tokenizer(self):
        return self.tok

    def submit(self, rids: list[str], ids: list[int], sampling: Sampling, max_tokens: int, force: _Force) -> None:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        args = request_args(force.budget, force.stop_ids, force.start_id, force.end_id, force.span, force.prefix_len)
        for i, rid in enumerate(rids):
            p = SamplingParams(n=1, temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k,
                               min_p=sampling.min_p, presence_penalty=sampling.presence_penalty,
                               frequency_penalty=sampling.frequency_penalty, seed=_seed(sampling, i),
                               stop=list(sampling.stop) or None, skip_special_tokens=sampling.skip_special_tokens,
                               max_tokens=max_tokens, output_kind=RequestOutputKind.FINAL_ONLY,
                               detokenize=bool(sampling.stop), extra_args=args)
            self.eng.add_request(rid, {"prompt_token_ids": ids}, p)

    def poll(self) -> list[tuple[str, list[int], str, object]]:
        return [(o.request_id, list(o.outputs[0].token_ids), o.outputs[0].finish_reason, o.outputs[0].stop_reason)
                for o in self.eng.step() if o.finished]

    def abort(self, rids: list[str]) -> None:
        self.eng.abort_request(rids)


def _seed(sampling: Sampling, i: int) -> int | None:
    return None if sampling.seed is None else sampling.seed + i


_IDS = itertools.count()


def _check_engine(vllm_config) -> None:
    """The engine must run the forcing processor, which only the V1 runner loads."""
    names = [p if isinstance(p, str) else f"{p.__module__}:{p.__qualname__}"
             for p in (vllm_config.model_config.logits_processors or [])]
    if PROCESSOR not in names or vllm_config.use_v2_model_runner:
        raise ValueError("Stream needs an engine from gpu_infer.load (V1 runner with the forcing processor)")


def _is_multimodal(model: str, revision: str | None) -> bool:
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model, revision=revision)
    return getattr(config, "vision_config", None) is not None
