"""Inkling completions in the form the task modules parse (Qwen's): `</think>` before the reply, tool calls as XML.

    prompt_ids(renderer, messages, tools) -> list[int]   chat prompt, with the tools declared when there are any
    reply_text(renderer, ids) -> str                      the reply's text, then each tool call as
                                                          `<tool_call><function=NAME><parameter=KEY>VALUE…`
    as_qwen(renderer, ids) -> str                         thinking + "</think>" + reply_text
    is_inkling(renderer) -> bool

`renderer` is tinker-cookbook's `tml_v0` renderer; `ids` are a completion's token ids from the token that opens the
model's message. Task modules (`when2call.choice`, `when2call.picked`, `feedback.choice`) then read Inkling completions
unchanged.
"""

from __future__ import annotations

import json


def prompt_ids(renderer, messages: list[dict], tools: list[dict] | None) -> list[int]:
    """`tools` are OpenAI-style ({"type": "function", "function": spec}); `messages` may open with a system message."""
    if tools:
        has_system = messages[0]["role"] == "system"
        system = messages[0]["content"] if has_system else ""
        specs = [tool["function"] for tool in tools]
        messages = renderer.create_conversation_prefix_with_tools(specs, system) + messages[has_system:]
    return renderer.build_generation_prompt(messages).to_ints()


def reply_text(renderer, ids: list[int]) -> str:
    from tinker_cookbook import renderers  # Lazy: absent from the vLLM job environment, which never samples Inkling

    message, _ = renderer.parse_response(ids)
    calls = [_call_xml(call.function.name, call.function.arguments) for call in message.get("tool_calls") or []]
    return "\n".join([renderers.get_text_content(message).strip(), *calls]).strip()


def as_qwen(renderer, ids: list[int]) -> str:
    message, _ = renderer.parse_response(ids)
    content = message["content"]
    parts = content if isinstance(content, list) else []
    thinking = "".join(part.get("thinking", "") for part in parts if isinstance(part, dict))
    return f"{thinking}\n</think>\n\n{reply_text(renderer, ids)}"


def is_inkling(renderer) -> bool:
    return hasattr(renderer.tokenizer, "tml_tokenizer")


def _call_xml(name: str, arguments: str) -> str:
    parameters = []
    for key, value in json.loads(arguments).items():
        text = value if isinstance(value, str) else json.dumps(value)
        parameters.append(f"<parameter={key}>\n{text}\n</parameter>")
    body = "\n".join(parameters)
    return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"
