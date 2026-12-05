"""The one way to read the Tinker API key and call Tinker's OpenAI-compatible endpoint (standard library only).

  tinker_key()                              the key: TINKER_API_KEY, else the key file
  chat(messages, model=, max_tokens=, ...)  one chat completion; waits out rate limits and server errors
  redact(text)                              text with every Tinker key replaced by REDACTED
  TINKER_OAI                                the endpoint's base URL

The key is read when a request is sent and travels only in its header: nothing here returns it or takes it as an
argument, so it cannot reach a saved config. A client that needs the key itself (litellm, the tinker SDK) gets
`tinker_key()` per call, never in settings it serialises, and passes what it saves through `redact`.
"""
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

TINKER_OAI = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
KEY_FILE = "~/.config/tinker/api-key"  # Default; TINKER_KEY_FILE overrides it. Keep the file mode 600.
_KEY = re.compile(r"tml-[A-Za-z0-9_-]{20,}")
_RETRY = (429, 500, 502, 503, 504)


def tinker_key() -> str:
    """The Tinker API key from TINKER_API_KEY, else from the file TINKER_KEY_FILE names (default KEY_FILE).
    Raises RuntimeError when neither holds one."""
    key = os.environ.get("TINKER_API_KEY", "").strip()
    if key:
        return key
    path = Path(os.environ.get("TINKER_KEY_FILE", KEY_FILE)).expanduser()
    if path.is_file() and (key := path.read_text().strip()):
        return key
    raise RuntimeError(f"No Tinker API key: set TINKER_API_KEY or put the key in {path}")


def chat(messages: list[dict], *, model: str, max_tokens: int, attempts: int = 8, timeout: float = 1800,
         **params) -> dict:
    """One sampled chat completion from Tinker (billed per token on paid model ids); `params` are further request
    fields (temperature, tools, ...). Returns `content`, `reasoning`, `finish_reason`, `usage`, `model` and
    `tool_calls`. Waits (30 s doubling to 10 min) on HTTP 429 and 5xx, and draws again on 422 (the sample called a
    tool none offered); raises RuntimeError on any other status or after `attempts` tries."""
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, **params}).encode()
    for attempt in range(attempts):
        # Python's default client name is rejected (403), so a generic one is sent.
        request = urllib.request.Request(TINKER_OAI + "/chat/completions", body, {
            "Authorization": f"Bearer {tinker_key()}", "Content-Type": "application/json",
            "User-Agent": "python-httpx/0.27.0"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 422:
                continue
            if error.code not in _RETRY:
                detail = redact(error.read(2000).decode(errors="replace"))
                raise RuntimeError(f"Tinker returned HTTP {error.code}: {detail}") from None
            time.sleep(min(600, 30 * 2 ** attempt))
            continue
        choice = reply["choices"][0]
        message = choice["message"]
        return {"content": message.get("content"), "reasoning": message.get("reasoning_content"),
                "finish_reason": choice.get("finish_reason"), "usage": reply.get("usage"), "model": model,
                "tool_calls": message.get("tool_calls")}
    raise RuntimeError("Tinker kept returning rate-limit, server or tool-call errors")


def redact(text: str) -> str:
    """`text` with every Tinker key (the `tml-` pattern, and the current key if one is set) replaced by REDACTED."""
    try:
        text = text.replace(tinker_key(), "REDACTED")
    except (RuntimeError, OSError):  # No key, or a key file this job cannot read
        pass
    return _KEY.sub("REDACTED", text)
