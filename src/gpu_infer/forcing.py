"""Budget forcing inside one vLLM request: the thinking state machine and per-request settings.

    Thinking(prompt_ids, budget, stop_ids, start_id, end_id, loop_span)
        .push(token), .next_forced() -> id | None, .count, .forced, .looped
                                        thinking state machine; the processor (processor.py) and Turn flags share it
    request_args(...) -> dict           the extra_args entry that turns forcing on for one request

Thinking counts every token after the last `<think>` (prompt included), as vLLM's native thinking_token_budget
does, and ends at the model's own `</think>`. When open thinking reaches `budget` tokens, or repeats itself verbatim
for `loop_span` tokens, the next tokens are forced to `stop_ids`, which must contain `</think>`. Forcing in the same
request keeps the sampling seed's random stream and lets presence/frequency penalties count the thinking tokens.

A request can mark its last `prefix_len` prompt tokens as an already generated part of the completion
(resampling from a prefix); processor.py then applies their presence/frequency penalties as if generated.
"""

from __future__ import annotations

KEY = "gpu_infer"
LOOP_NGRAM = 32  # a loop: each new thinking token closes a 32-gram already seen in this thinking span


class Thinking:
    """Thinking state of one completion after `prompt_ids`; `push` each generated token in order."""

    def __init__(self, prompt_ids: list[int], budget: int, stop_ids: list[int], start_id: int, end_id: int,
                 loop_span: int | None = None):
        self.budget, self.stop, self.start_id, self.end_id, self.span = budget, stop_ids, start_id, end_id, loop_span
        self.forced = self.looped = False
        self._forcing: int | None = None  # index of the next stop id to force
        last = {t: i for i, t in enumerate(prompt_ids) if t in (start_id, end_id)}
        self.open = last.get(start_id, -1) > last.get(end_id, -1)
        self.count = 0
        self._reset_loop()
        if self.open:
            for t in prompt_ids[last[start_id] + 1:]:
                self._think(t)
            self._check()

    def next_forced(self) -> int | None:
        return None if self._forcing is None else self.stop[self._forcing]

    def push(self, t: int) -> None:
        if self._forcing is not None:
            self._forcing += 1
            if self._forcing == len(self.stop):
                self._forcing = None
            if t == self.end_id:
                self.open = False
        elif not self.open:
            if t == self.start_id:
                self.open, self.count = True, 0
                self._reset_loop()
                self._check()
        elif t == self.end_id:
            self.open = False
        else:
            self._think(t)
            self._check()

    def _think(self, t: int) -> None:
        self.count += 1
        if self.span is None:
            return
        self._window.append(t)
        if len(self._window) >= LOOP_NGRAM:
            h = hash(tuple(self._window[-LOOP_NGRAM:]))
            self._run = self._run + 1 if h in self._seen else 0
            self._seen.add(h)
            del self._window[:-LOOP_NGRAM]

    def _check(self) -> None:
        if self.open and self._forcing is None and not self.forced:
            looped = self.span is not None and self._run >= self.span
            if looped or self.count >= self.budget:
                self.forced, self.looped, self._forcing = True, looped, 0

    def _reset_loop(self) -> None:
        self._window: list[int] = []
        self._seen: set[int] = set()
        self._run = 0


def request_args(budget: int, stop_ids: list[int], start_id: int, end_id: int, loop_span: int | None,
                 prefix_len: int) -> dict:
    return {KEY: {"budget": budget, "stop_ids": list(stop_ids), "start_id": start_id, "end_id": end_id,
                  "loop_span": loop_span, "prefix_len": prefix_len}}
