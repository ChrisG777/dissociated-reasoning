"""Plain LLM calls through the Claude Code and Codex CLIs, with as little agent context as they allow.

ask(system=, user=, model=, schema=, effort=) -> str | dict   one call with retries; no API keys needed
agent(system=, user=, model=, cwd=, read=) -> str               one sandboxed Codex agent run with a shell (no retries)
Refused, NotConfigured                                          usage-policy refusal; bad/paid login (never retried)

Every call names `system=` and `user=`: `system` fills the model's system-prompt slot verbatim,
`user` is the only user message. Put instructions in `system` and the material to
process in `user`. What else each CLI adds is listed in the README, verified by capturing requests.
"""
import functools
import json
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import jsonschema

CLAUDE_TOKEN_FILE = Path(os.environ.get("HEADLESS_CLAUDE_TOKEN_FILE", Path.home() / ".config/headless-llm/claude-token"))
CODEX_HOME = Path(os.environ.get("HEADLESS_CODEX_HOME", Path.home() / ".codex-headless"))


class Refused(RuntimeError):
    """The provider refused the request under its usage policy; retrying will not help."""


class InvalidReply(ValueError):
    """The reply is not the requested JSON."""


class NotConfigured(RuntimeError):
    """Missing or wrong login (e.g. an API key that would bill per token); never retried."""


def ask(*, system: str, user: str, model: str, schema: dict | None = None, effort: str | None = None,
        attempts: int = 6, timeout: float = 1800) -> str | dict:
    """One tool-free, sessionless call on the CLI's subscription login.

    system: instructions; sent verbatim in the system-prompt slot.
    user: the only user message, sent verbatim.
    model: `claude-*` uses Claude Code's plugin call `$.model.complete` (via `claude -p`) with the
        subscription token in CLAUDE_TOKEN_FILE; any other name uses `codex exec` with the ChatGPT login
        in CODEX_HOME. API keys are refused, so calls count against subscription limits and are never
        billed per token.
    schema: JSON Schema for the reply; the parsed object is returned instead of text. Claude gets it as
        text appended to the system prompt (_SCHEMA_INSTRUCTION) and its reply is validated here.
    effort: reasoning effort; None keeps the CLI's default (`medium` for Claude, as `claude -p` uses).
    Retries CLI failures with exponential backoff (rate limits can last minutes) and raises RuntimeError
    after `attempts`. A Claude refusal raises Refused at once. Invalid replies are retried at once; if every
    attempt gave one, Claude raises Refused: `$.model.complete` reports no stop reason, so a reply cut short
    by a safety refusal can only be seen as text that is not the requested JSON.
    """
    once = _claude_once if model.startswith("claude") else _codex_once
    invalid = 0
    for attempt in range(attempts):
        try:
            return once(system, user, model, schema, effort, timeout)
        except (Refused, NotConfigured):
            raise
        except InvalidReply as e:
            error, invalid = str(e)[-500:], invalid + 1
            continue
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
            error = str(e)[-500:]
        if attempt + 1 < attempts:
            time.sleep(min(30 * 2 ** attempt, 600) + random.random() * 10)
    if invalid == attempts and model.startswith("claude"):
        raise Refused(f"no valid JSON reply in {attempts} attempts (likely cut short by a refusal): {error}")
    raise RuntimeError(f"{model} failed after {attempts} attempts: {error}")


def agent(*, system: str, user: str, model: str, cwd: str | Path, read: tuple[str | Path, ...] = (),
          effort: str | None = None, timeout: float = 4 * 3600) -> str:
    """One Codex agent run with a shell, confined by Codex's OS sandbox; returns its final message.

    system: task instructions, sent as developer instructions after Codex's own agent prompt.
    user: the only user message.
    model: a Codex model (ChatGPT login in CODEX_HOME; API keys are refused).
    cwd: the agent's working directory and the only place its commands can write (besides temp directories).
    read: further files or directories its commands may read. Everything else outside `cwd`, `read` and the
        platform's minimal system paths is unreadable, and commands have no network (_agent_permissions).
        Only the model's shell commands are confined; Codex itself still talks to OpenAI.
    Side effects: `cwd/codex-events.jsonl` receives Codex's JSONL event stream (every command and its output),
    appended as the run proceeds. No user config, AGENTS.md, skills, web search, MCP apps or subagents.
    Never retried: a run is long and not idempotent. Raises RuntimeError if Codex fails or gives no final message,
    subprocess.TimeoutExpired after `timeout` seconds (the process group is killed).
    """
    if model.startswith("claude"):
        raise ValueError("agent() supports Codex models only")
    _check_codex_login()
    cwd = Path(cwd).resolve()
    with tempfile.TemporaryDirectory(prefix="headless-codex-agent-") as tmp:
        out = Path(tmp) / "out"
        command = ["codex", "exec", *_AGENT_FLAGS, *_agent_permissions(cwd, read), "-C", str(cwd), "-m", model,
                   "-c", f"developer_instructions={json.dumps(system)}", "--json", "-o", str(out)]
        command += ["-c", f"model_reasoning_effort={json.dumps(effort)}"] if effort else []
        with open(cwd / "codex-events.jsonl", "a") as events:
            stderr = _run_codex([*command, "-"], user, timeout, stdout=events)
        if not out.exists():
            raise RuntimeError(f"codex agent produced no final message: {stderr[-300:]}")
        return out.read_text()


# Claude calls go through a Claude Code plugin calling `$.model.complete`, the one route whose request
# carries no Claude Code identity line ("You are a Claude agent, built on ...") before our system prompt.
# The prompt of `claude -p` is the path of a JSON request; the plugin answers it and drops the prompt,
# so the main agent loop never sends a request. The flags keep settings files (hooks, CLAUDE.md,
# installed plugins), MCP servers, slash commands and saved sessions out of that run.
_CLAUDE_FLAGS = ["--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
                 "--no-session-persistence"]
_CLAUDE_PLUGIN = {
    ".claude-plugin/plugin.json": '{"name": "headless-llm", "version": "0.1.0", '
                                  '"description": "Answer a request file with one $.model.complete call"}',
    "hooks/hooks.json": '{"modules": ["./register.ts"]}',
    "hooks/register.ts": """import type { Register } from 'claude-code'

// The prompt is the path of a JSON request {out, user, ...ModelCompleteRequest}; the result goes to `out`.
export const register: Register = on => {
  on('prompt.submit', async ($, e) => {
    const { out, user, ...request } = JSON.parse(await $.fs.read(e.text.trim()))
    await $.fs.write(out, JSON.stringify(await $.model.complete({ ...request, prompt: user })))
    return { drop: 'answered by headless-llm' }
  })
}
""",
}
_CLAUDE_DEFAULT_EFFORT = "medium"  # What `claude -p` sends when no effort is given.
_CLAUDE_MAX_TOKENS = 64000  # The most `$.model.complete` allows; thinking counts against it.
_SCHEMA_INSTRUCTION = "\n\nReply with only a JSON object that matches this JSON Schema:\n"
# Env vars that would switch billing to an API key or leak a parent Claude Code session into the call.
_CLAUDE_ENV_DROP = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_AGENT_SDK_")
# The billing block ("x-anthropic-billing-header: ...") stays on: subscription requests without it are
# answered 429, and the API strips it before the model.
_CLAUDE_ENV = {
    "ANTHROPIC_BETAS": "oauth-2025-04-20",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_REFUSAL_RETRY": "1",  # Else a refusal is retried with an added "do not produce that" nudge,
    "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",  # and some categories are re-asked to an older model.
}

# Flags that strip Codex down: ephemeral, read-only, no config.toml, AGENTS.md, skills, environment,
# permission or collaboration blocks, and no tools. The tools mostly come from the model catalog, so
# each call also passes a patched catalog (_codex_catalog) and the system prompt via model_instructions_file.
_CODEX_FLAGS = [
    "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "-s", "read-only",
    *[arg for f in ["multi_agent", "goals", "shell_tool", "apps", "image_generation", "view_image"]
      for arg in ("--disable", f)],
    *[arg for c in ['web_search="disabled"', "project_doc_max_bytes=0", "include_permissions_instructions=false",
                    "include_environment_context=false", "include_collaboration_mode_instructions=false",
                    "skills.include_instructions=false", "tools.experimental_request_user_input.enabled=false"]
      for arg in ("-c", c)],
]
# Catalog fields that add agent tools (code-mode exec/wait, collaboration, clock, apply_patch) or send the
# system prompt twice (responses-lite).
_CODEX_CATALOG_PATCH = {"tool_mode": None, "multi_agent_version": None, "apply_patch_tool_type": None,
                        "experimental_supported_tools": [], "use_responses_lite": False}


def _claude_once(system: str, user: str, model: str, schema: dict | None, effort: str | None,
                 timeout: float) -> str | dict:
    if schema:
        system += _SCHEMA_INSTRUCTION + json.dumps(schema)
    env = ({k: v for k, v in os.environ.items() if not k.startswith(_CLAUDE_ENV_DROP)} | _CLAUDE_ENV
           | {"ANTHROPIC_AUTH_TOKEN": _claude_token()})
    with tempfile.TemporaryDirectory(prefix="headless-claude-") as tmp:
        request, out = Path(tmp) / "request.json", Path(tmp) / "out.json"
        request.write_text(json.dumps({"model": model, "system": system, "user": user, "out": str(out),
                                       "effort": effort or _CLAUDE_DEFAULT_EFFORT, "maxTokens": _CLAUDE_MAX_TOKENS,
                                       "timeoutMs": int(timeout * 1000)}))
        command = ["claude", "-p", *_CLAUDE_FLAGS, "--plugin-dir", str(_claude_plugin()), str(request)]
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd="/",
                                env=env, timeout=timeout + 120)
        if not out.exists():
            raise RuntimeError(f"claude exited {result.returncode} without a reply: {result.stderr[-300:]} "
                               f"{result.stdout[-300:]}")
        reply = json.loads(out.read_text())
    if reply.get("reason") == "empty-reply":  # How a refusal arrives: no text, after one request.
        raise Refused(f"{model} returned no text")
    if not reply["isAnswered"]:
        raise RuntimeError(f"claude call not answered: {reply}")
    return _parse_json(reply["text"], schema) if schema else reply["text"]


@functools.cache
def _claude_plugin() -> Path:
    """Write the plugin answering request files (_CLAUDE_PLUGIN) to a fresh folder; once per process."""
    root = Path(tempfile.mkdtemp(prefix="headless-claude-plugin-"))
    for name, text in _CLAUDE_PLUGIN.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def _parse_json(text: str, schema: dict) -> dict:
    """The first JSON object in a reply (surrounding prose or a ```json fence allowed), checked against `schema`;
    ValueError, with the reply's start, if there is none or it does not match."""
    start = text.find("{")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else (None, 0)
        jsonschema.validate(value, schema)
    except (json.JSONDecodeError, jsonschema.ValidationError) as e:
        raise InvalidReply(f"reply is not a JSON object matching the schema ({getattr(e, 'message', e)}): {text[:300]!r}")
    return value


def _claude_token() -> str:
    """The subscription token from `claude setup-token`; anything else (e.g. an API key) is refused."""
    if not CLAUDE_TOKEN_FILE.exists():
        raise NotConfigured(f"No Claude token at {CLAUDE_TOKEN_FILE}; run `claude setup-token` and save the token there.")
    token = CLAUDE_TOKEN_FILE.read_text().strip()
    if not token.startswith("sk-ant-oat"):
        raise NotConfigured(f"{CLAUDE_TOKEN_FILE} does not hold a subscription token (sk-ant-oat...); refusing to bill an API key.")
    return token


def _codex_once(system: str, user: str, model: str, schema: dict | None, effort: str | None,
                timeout: float) -> str | dict:
    _check_codex_login()
    with tempfile.TemporaryDirectory(prefix="headless-codex-") as tmp:
        tmp = Path(tmp)
        (tmp / "system.md").write_text(system)
        (tmp / "work").mkdir()
        command = ["codex", "exec", *_CODEX_FLAGS, "-C", str(tmp / "work"), "-m", model,
                   "-c", f"model_catalog_json={json.dumps(str(_codex_catalog(model)))}",
                   "-c", f"model_instructions_file={json.dumps(str(tmp / 'system.md'))}", "-o", str(tmp / "out")]
        command += ["-c", f"model_reasoning_effort={json.dumps(effort)}"] if effort else []
        if schema:
            (tmp / "schema.json").write_text(json.dumps(_strict(schema)))
            command += ["--output-schema", str(tmp / "schema.json")]
        stderr = _run_codex([*command, "-"], user, timeout)
        if not (tmp / "out").exists():
            raise RuntimeError(f"codex produced no output: {stderr[-300:]}")
        text = (tmp / "out").read_text()
    return json.loads(text) if schema else text


# Agent runs keep Codex's own prompt and shell, and drop everything from the user's setup.
_AGENT_FLAGS = [
    "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check",
    *[arg for f in ["multi_agent", "goals", "apps", "image_generation"] for arg in ("--disable", f)],
    *[arg for c in ['web_search="disabled"', "project_doc_max_bytes=0", "skills.include_instructions=false",
                    "tools.experimental_request_user_input.enabled=false", 'approval_policy="never"']
      for arg in ("-c", c)],
]


def _agent_permissions(cwd: Path, read: tuple[str | Path, ...]) -> list[str]:
    """Flags for a Codex permission profile: write `cwd` and temp directories, read those plus `read` and the
    minimal system paths and the Codex binary's folder, no network."""
    codex = Path(shutil.which("codex")).resolve().parent  # Linux: the sandbox re-executes the Codex binary
    filesystem = {":minimal": "read", ":tmpdir": "write", str(cwd): "write"} | {
        str(Path(p).resolve()): "read" for p in (codex, *read)}
    table = ", ".join(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in filesystem.items())
    return ["-c", 'default_permissions="agent"', "-c", f"permissions.agent.filesystem={{{table}}}",
            "-c", "permissions.agent.network.enabled=false"]


def _check_codex_login() -> None:
    """Require a ChatGPT-plan login in CODEX_HOME, never an API key."""
    auth = CODEX_HOME / "auth.json"
    if not auth.exists():
        raise NotConfigured(f"Codex is not logged in at {CODEX_HOME}; run "
                      f"`mkdir -p {CODEX_HOME} && CODEX_HOME={CODEX_HOME} codex login`.")
    login = json.loads(auth.read_text())
    if login.get("auth_mode") != "chatgpt" or login.get("OPENAI_API_KEY"):
        raise NotConfigured(f"{auth} is not a ChatGPT-plan login without an API key; refusing to bill an API key.")


@functools.cache
def _codex_catalog(model: str) -> Path:
    """Write a one-model catalog: Codex's current entry for `model` with its agent-tool fields turned off."""
    result = subprocess.run(["codex", "debug", "models"], capture_output=True, text=True, timeout=120,
                            env=_codex_env())
    entries = [m for m in json.loads(result.stdout)["models"] if m["slug"] == model]
    if not entries:
        raise ValueError(f"{model} is not in Codex's model catalog")
    fd, path = tempfile.mkstemp(prefix=f"headless-codex-catalog-{model}-", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({"models": [entries[0] | _CODEX_CATALOG_PATCH]}, f)
    return Path(path)


def _run_codex(command: list[str], user: str, timeout: float, stdout=subprocess.PIPE) -> str:
    """Run codex in its own process group so a timeout kills its helper processes too; returns stderr."""
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=subprocess.PIPE,
                            text=True, start_new_session=True, env=_codex_env())
    try:
        _, stderr = proc.communicate(user, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"codex exited {proc.returncode}: {stderr[-300:]}")
    return stderr


def _codex_env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")} | {
        "CODEX_HOME": str(CODEX_HOME)}


def _strict(node):
    """OpenAI structured outputs need an explicit type next to enum."""
    if isinstance(node, dict):
        node = {k: _strict(v) for k, v in node.items()}
        if "enum" in node and "type" not in node:
            node["type"] = "string"
        return node
    return [_strict(v) for v in node] if isinstance(node, list) else node
