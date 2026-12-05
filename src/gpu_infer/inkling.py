"""Inkling (Thinking Machines) chat format for budget-forced generation on Tinker.

    Inkling(model)                        tokenizer, renderer and channel token ids (needs tinker-cookbook)
        .chat_ids(messages, effort) -> ids    chat prompt, ending before the reply
        .open_thinking                        prefix ids that open the reply's thinking channel
        .forcing                              Stream / generate keyword arguments: markers and the forced stop, as ids
        .split(ids) -> (thinking, answer)     each channel's token ids; answer is None if text never opened
        .decode(ids) -> str
    INKLING                               model-name prefix of Inkling checkpoints

A reply is `<|message_model|><|content_thinking|>` thinking `<|end_message|><|message_model|><|content_text|>` text
`<|end_message|><|content_model_end_sampling|>`. Inkling has no Hugging Face chat template and its tokenizer does not
parse channel tokens from text, so the markers and the forced stop reach Stream as token ids. Stream budgets only
thinking that is open at the end of prompt + prefix, so pass `open_thinking` as the prefix. The effort level is a
system line, not a limit: on olympiad proofs median thinking was 27K tokens at effort 0, and half the samples were
still thinking at 32K at every effort (2026-11-27), so bound thinking with `think_budget`.

    fmt = Inkling("thinkingmachines/Inkling-2-Mini")
    engine = load(model, backend="tinker", max_model_len=65536)
    turns = generate(engine, [fmt.chat_ids(chat) for chat in chats], sampling, think_budget=8192, answer_budget=8192,
                     prefixes=[fmt.open_thinking] * len(chats), **fmt.forcing)
    thinking, answer = fmt.split(turns[0].ids)
"""

from __future__ import annotations

INKLING = "thinkingmachines/Inkling"
RENDERER = "tml_v0"
EFFORT = 0.9  # The renderer's default


class Inkling:
    """Chat format of one Inkling checkpoint (`model` may carry Tinker's `:peft:...` suffix)."""

    def __init__(self, model: str):
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        self.tok = get_tokenizer(model.split(":")[0])
        self.renderer = renderers.get_renderer(RENDERER, self.tok)
        special = self.tok.tml_tokenizer.encode_special
        self.message_model, self.thinking_id = special("message_model"), special("content_thinking")
        self.text_id, self.end_id = special("content_text"), special("end_message")

    @property
    def open_thinking(self) -> list[int]:
        return [self.message_model, self.thinking_id]

    @property
    def forcing(self) -> dict:
        """Thinking runs from the thinking channel to its end of message; the forced stop opens the text channel."""
        return {"markers": (self.thinking_id, self.end_id),
                "stop_thinking": [self.end_id, self.message_model, self.text_id]}

    def chat_ids(self, messages: list[dict], effort: float = EFFORT) -> list[int]:
        return self.renderer.build_generation_prompt(messages, effort=effort).to_ints()

    def split(self, ids: list[int]) -> tuple[list[int], list[int] | None]:
        """(thinking, answer) token ids of a completion that includes its opening tokens. Each channel ends at its
        end of message, so the sampler's stop marker after the text is never part of the answer."""
        thinking = self._channel(ids, ids.index(self.thinking_id)) if self.thinking_id in ids else []
        if self.text_id not in ids:
            return thinking, None
        return thinking, self._channel(ids, len(ids) - 1 - ids[::-1].index(self.text_id))

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def _channel(self, ids: list[int], opened_at: int) -> list[int]:
        body = ids[opened_at + 1:]
        return body[:body.index(self.end_id)] if self.end_id in body else body
