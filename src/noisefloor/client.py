"""The one client wrapper for every model call (docs/BUILD_BRIEF.md section 8).

Every call goes through :class:`Client`, which:

* refuses all calls when ``NOISEFLOOR_NO_MODELS=1`` (the offline demo and ship-check);
* refuses Claude calls while the billing guard is tripped (``ANTHROPIC_API_KEY``,
  ``ANTHROPIC_AUTH_TOKEN``, ``ANTHROPIC_BASE_URL``, or any ``CLAUDE_CODE_USE_*``, in the
  environment or in a settings file's ``env`` block, or a credential-helper setting such as
  ``apiKeyHelper``; :func:`billing_guard_findings`), and never uses ``--bare``;
* enforces the daily caps in budget.toml times the cap share;
* caches responses by a content hash of the full request, so a banked call is
  never re-run;
* appends one line per call (tokens, wall time, cache hit) to the usage ledger.
  ``total_cost_usd`` from Claude stream-json is logged as ``plan_equivalent_usd``
  (an API-price estimate), never as cash; ``cash_usd`` is always 0.

Backends: ``openai-local`` (an OpenAI-compatible server on loopback, such as
llama.cpp's ``llama-server``) and ``claude`` (headless Claude Code: single calls through
:meth:`Client.chat`, subject runs through :meth:`Client.agent_run`).

Every Claude child gets a clean environment (:func:`claude_child_env`: parent-session
markers and other services' credentials removed, CLAUDE.md files and auto memory off)
and is read as it streams (:class:`ClaudeStream`). It is stopped at once if it does not
report the plan login before any output (an init event whose ``apiKeySource`` is ``none``),
if the plan refuses it or reports paid extra usage (:class:`UsageLimitError`: stop
launching Claude runs), or if it passes its turn cap or wall-clock limit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO / "artifacts" / "usage" / "ledger.jsonl"
# Claude runs on Raj's machine log here, so the two machines never append to one file.
CLAUDE_LEDGER = REPO / "artifacts" / "usage" / "ledger-claude.jsonl"
DEFAULT_CACHE = REPO / "runs" / "cache" / "llm"
GUARD_EXACT = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
GUARD_PREFIX = "CLAUDE_CODE_USE_"
# Settings that make Claude Code fetch credentials other than the plan login (section 8).
CREDENTIAL_HELPERS = ("apiKeyHelper", "awsCredentialExport", "awsAuthRefresh", "gcpAuthRefresh")
PARENT_MARKERS = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")
# --restricted ignores user, project, and local settings, but managed settings still apply,
# and so do the drop-in files of a managed-settings.d folder beside each of these files.
MANAGED_SETTINGS = (
    Path("/etc/claude-code/managed-settings.json"),
    Path("/Library/Application Support/ClaudeCode/managed-settings.json"),
)
# Credentials for other services never reach a Claude child (section 8 sandboxing). Names
# are compared in upper case, so they match in any letter case.
CHILD_SECRET_NAMES = frozenset(
    {
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GITHUB_MODELS_TOKEN",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "SSH_AUTH_SOCK",
        "DOCKER_AUTH_CONFIG",
        "KUBECONFIG",
        # Programs that hand out credentials, and extra headers on every API request.
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "ANTHROPIC_CUSTOM_HEADERS",
    }
)
# GIT_CONFIG* covers GIT_CONFIG_COUNT, GIT_CONFIG_KEY_n, GIT_CONFIG_VALUE_n, and
# GIT_CONFIG_PARAMETERS, which inject git configuration such as http.extraHeader; the child
# gets its own git switches from CHILD_SWITCHES.
CHILD_SECRET_PREFIXES = ("AWS_", "AZURE_", "GOOGLE_", "GCLOUD_", "OPENAI_", "GIT_CONFIG")
CHILD_SECRET_PARTS = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY", "APIKEY")
CHILD_SECRET_SUFFIXES = ("_KEY", "_PWD")
# A URL with a user name or password before its host (scheme://user:password@host).
URL_USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/?#@\s]+@")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
CHILD_SWITCHES = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",  # Raj's CLAUDE.md files stay out of the child
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",  # and so does his auto memory
    "DISABLE_AUTOUPDATER": "1",  # the CLI does not update itself while a slice runs
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
}
LIMIT_TEXT = re.compile(r"usage limit|limit reached|extra usage|credit balance", re.IGNORECASE)
# llama-server's error when a request does not fit the context ("exceed_context_size_error").
_CONTEXT_TEXT = re.compile(r"exceed_context_size|exceeds the available context", re.IGNORECASE)
CLAUDE_MODELS = ("haiku", "sonnet", "opus")
UNCAPPED_KINDS = frozenset({"agent_step"})  # steps of a run already counted as an agent_run
KIND_CAPS = {
    "agent_run": "claude_agent_runs_per_day",
    "single_call": "claude_single_calls_per_day",
    "review_run": "claude_review_runs_per_day",
}


class ModelCallRefusedError(RuntimeError):
    """A call was refused before reaching any model (guard, cap, or kill switch)."""


class UsageLimitError(ModelCallRefusedError):
    """The plan refused a call or reported paid extra usage: stop launching Claude runs.

    ``resets_at`` is the plan's reset time (Unix seconds) when the child reported one.
    """

    def __init__(self, message: str, resets_at: int | None = None) -> None:
        """Keep the message and the reset time."""
        super().__init__(message)
        self.resets_at = resets_at


class BackendError(RuntimeError):
    """The backend failed (connection, HTTP, or malformed response)."""


class BackendTimeoutError(BackendError):
    """A model call ran out of time (the episode's wall clock, not the infrastructure)."""


class ContextLimitError(BackendError):
    """The conversation no longer fits the model's context window (caused by the episode)."""


@dataclass(frozen=True)
class ChatRequest:
    """A chat completion request. Everything here is part of the cache key.

    ``extra`` holds other OpenAI request fields (such as ``tool_choice``) as
    ``(name, JSON-encoded value)`` pairs, forwarded verbatim to the backend.
    """

    backend: str
    model: str
    messages: tuple[Mapping[str, Any], ...]
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int | None = None
    stop: tuple[str, ...] = ()
    tools: tuple[Mapping[str, Any], ...] = ()
    extra: tuple[tuple[str, str], ...] = ()
    salt: str = ""

    def key(self) -> str:
        """SHA-256 of the canonical JSON of the request."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), default=list)
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class ChatResponse:
    """A model response with usage accounting."""

    text: str
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    wall_s: float = 0.0
    finish_reason: str = ""
    cached: bool = False
    plan_equivalent_usd: float = 0.0
    model_id: str = ""
    cli_version: str = ""  # Claude Code version a Claude child reported ("" otherwise)


def is_guard_name(name: str) -> bool:
    """True for a variable name on the section 8 guard list (exact case, as the CLI reads it)."""
    return name in GUARD_EXACT or name.startswith(GUARD_PREFIX)


def claude_settings_files(env: Mapping[str, str] | None = None) -> list[Path]:
    """The Claude Code settings files the billing guard reads.

    The user's and this repository's settings, the managed settings files and the
    ``*.json`` drop-ins of the ``managed-settings.d`` folder beside each, and, when
    ``CLAUDE_CONFIG_DIR`` is set, the settings files in that directory (the CLI's user
    settings then live there instead of in ``~/.claude``).
    """
    env = os.environ if env is None else env
    files = [
        Path.home() / ".claude" / "settings.json",
        Path.home() / ".claude" / "settings.local.json",
        REPO / ".claude" / "settings.json",
        REPO / ".claude" / "settings.local.json",
    ]
    for managed in MANAGED_SETTINGS:
        files.append(managed)
        try:
            files += sorted(managed.with_name("managed-settings.d").glob("*.json"))
        except OSError:
            continue
    config_dir = env.get("CLAUDE_CONFIG_DIR")
    if config_dir:
        base = Path(config_dir).expanduser()
        files += [base / "settings.json", base / "settings.local.json"]
    return files


def settings_guard_findings(path: Path) -> list[str]:
    """What in one settings file trips the guard: credential helpers and guard names.

    A credential-helper key (:data:`CREDENTIAL_HELPERS`) at the top level, or a guard
    variable in the file's ``env`` block (which the CLI exports to its own process). Names
    only, never values; a missing or unreadable file contributes nothing.
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    found = [f"{key} in {path}" for key in CREDENTIAL_HELPERS if key in data]
    block = data.get("env")
    if isinstance(block, dict):
        names = sorted(str(name) for name in block if is_guard_name(str(name)))
        found += [f"{name} in the env block of {path}" for name in names]
    return found


def billing_guard_findings(
    env: Mapping[str, str] | None = None, settings_files: Iterable[Path] | None = None
) -> list[str]:
    """Names of variables or settings that trip the section 8 billing guard.

    Guard variables in ``env`` (the process environment by default), then what each
    settings file holds (:func:`settings_guard_findings`), reading
    :func:`claude_settings_files` unless ``settings_files`` is given. Names only.
    """
    env = os.environ if env is None else env
    found = [n for n in GUARD_EXACT if n in env]
    found += sorted(n for n in env if n.startswith(GUARD_PREFIX))
    files = claude_settings_files(env) if settings_files is None else settings_files
    for path in dict.fromkeys(files):  # a file listed twice is read once
        found += settings_guard_findings(path)
    return found


def _child_drops(name: str, value: str) -> bool:
    """Whether a variable stays out of a Claude child's environment (see claude_child_env)."""
    if name == "CLAUDE_CODE_OAUTH_TOKEN" or is_guard_name(name):
        return False
    upper = name.upper()
    if upper in PARENT_MARKERS or upper in CHILD_SECRET_NAMES:
        return True
    if upper.startswith((*CHILD_SECRET_PREFIXES, "CLAUDE_CODE_")):
        return True
    if any(part in upper for part in CHILD_SECRET_PARTS) or upper.endswith(CHILD_SECRET_SUFFIXES):
        return True
    return URL_USERINFO.search(value) is not None


def claude_child_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a Claude child.

    Removes the parent-session markers, other services' credentials, and variables that
    inject git configuration or credential programs: names on the lists above, names
    containing TOKEN, SECRET, PASSWORD, CREDENTIAL, API_KEY, or APIKEY or ending in _KEY or
    _PWD, all compared in any letter case, and any value holding a URL with a user name or
    password (a proxy URL with a password too, so such a proxy must be set up another way).
    Keeps the plan login (``HOME``, ``CLAUDE_CONFIG_DIR``, ``CLAUDE_CODE_OAUTH_TOKEN``) and
    proxy settings without credentials, and turns off CLAUDE.md loading and auto memory so
    Raj's personal instructions do not reach subject runs. Billing-guard variables are not
    removed: while any is set no Claude child is launched at all.
    """
    src = os.environ if base is None else base
    env = {name: value for name, value in src.items() if not _child_drops(name, value)}
    env.update(CHILD_SWITCHES)
    return env


def effective_caps(budget_path: Path, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Caps from budget.toml with every ``claude_*`` cap times the share, rounded down."""
    env = os.environ if env is None else env
    with budget_path.open("rb") as fh:
        caps = tomllib.load(fh)
    share = float(caps.get("cap_share", 1.0))
    if env.get("CAP_SHARE"):
        share = min(share, float(env["CAP_SHARE"]))
    share = max(0.0, min(1.0, share))
    return {k: math.floor(v * share) if k.startswith("claude_") else v for k, v in caps.items()}


@dataclass
class Ledger:
    """Append-only JSON Lines usage ledger."""

    path: Path

    def append(self, entry: Mapping[str, Any]) -> None:
        """Append one entry (adds ``ts`` and ``cash_usd = 0``); one write, so lines stay whole."""
        row = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "cash_usd": 0, **entry}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, sort_keys=True) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)

    def entries(self) -> list[dict[str, Any]]:
        """All entries (empty if the ledger does not exist)."""
        if not self.path.exists():
            return []
        return [json.loads(ln) for ln in self.path.read_text().splitlines() if ln.strip()]

    def count_today(self, kind: str, day: str | None = None) -> int:
        """Entries of ``kind`` dated today (UTC), excluding cache hits."""
        day = day or datetime.now(UTC).date().isoformat()
        return sum(
            1
            for e in self.entries()
            if e.get("kind") == kind
            and str(e.get("ts", "")).startswith(day)
            and not e.get("cached")
        )


@dataclass
class Client:
    """The single entry point for model calls."""

    ledger: Ledger = field(default_factory=lambda: Ledger(DEFAULT_LEDGER))
    cache_dir: Path = DEFAULT_CACHE
    caps: Mapping[str, Any] = field(default_factory=lambda: effective_caps(REPO / "budget.toml"))
    label: str = ""
    base_urls: Mapping[str, str] = field(default_factory=dict)
    claude_bin: str = "claude"

    def _check_allowed(self, request: ChatRequest, kind: str) -> None:
        if os.environ.get("NOISEFLOOR_NO_MODELS") == "1":
            raise ModelCallRefusedError("model calls are disabled (NOISEFLOOR_NO_MODELS=1)")
        if request.backend == "claude":
            guard = billing_guard_findings()
            if guard:
                raise ModelCallRefusedError(
                    "billing guard tripped by " + ", ".join(guard) + "; add to Needs Raj"
                )
            if kind in UNCAPPED_KINDS:
                return
            cap_name = KIND_CAPS.get(kind)
            if cap_name is None:
                raise ModelCallRefusedError(f"unknown Claude call kind {kind!r}")
            if self.ledger.count_today(kind) >= int(self.caps[cap_name]):
                raise ModelCallRefusedError(f"daily cap {cap_name} = {self.caps[cap_name]} reached")

    def start_agent_run(self, model: str) -> None:
        """Check the guard and the daily run cap, then log one Claude ``agent_run``."""
        probe = ChatRequest(backend="claude", model=model, messages=())
        self._check_allowed(probe, "agent_run")
        self.ledger.append(
            {
                "kind": "agent_run",
                "backend": "claude",
                "model": model,
                "label": self.label,
                "cached": False,
            }
        )

    def log_usage(
        self,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        wall_s: float,
        plan_equivalent_usd: float,
        turns: int,
    ) -> None:
        """Log a Claude Code run's usage (tokens, turns, API-price estimate; never cash)."""
        self.ledger.append(
            {
                "kind": "agent_usage",
                "backend": "claude",
                "model": model,
                "label": self.label,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "wall_s": round(wall_s, 3),
                "plan_equivalent_usd": plan_equivalent_usd,
                "turns": turns,
                "cached": False,
            }
        )

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def chat(
        self, request: ChatRequest, *, kind: str = "local", timeout: float = 600.0
    ) -> ChatResponse:
        """Run (or replay from cache) one chat request."""
        self._check_allowed(request, kind)
        key = request.key()
        path = self._cache_path(key)
        if path.exists():
            data = json.loads(path.read_text())
            response = ChatResponse(
                **{**data, "tool_calls": tuple(data["tool_calls"]), "cached": True}
            )
        else:
            if request.backend == "openai-local":
                response = self._openai_local(request, timeout)
            elif request.backend == "claude":
                response = self._claude_single(request, timeout)
            else:
                raise ValueError(f"unknown backend {request.backend!r}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(response), sort_keys=True))
            tmp.replace(path)
        self.ledger.append(
            {
                "kind": kind,
                "backend": request.backend,
                "model": request.model,
                "label": self.label,
                "key": key[:16],
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "wall_s": round(response.wall_s, 3),
                "cached": response.cached,
                "plan_equivalent_usd": response.plan_equivalent_usd,
            }
        )
        return response

    def _openai_local(self, request: ChatRequest, timeout: float) -> ChatResponse:
        base = self.base_urls.get(request.model) or self.base_urls.get("*")
        if not base:
            raise BackendError(f"no base URL configured for {request.model!r}")
        if not is_loopback_url(base):
            raise ModelCallRefusedError("openai-local backend only talks to loopback servers")
        body: dict[str, Any] = {
            "model": request.model,
            "messages": list(request.messages),
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.seed is not None:
            body["seed"] = request.seed
        if request.stop:
            body["stop"] = list(request.stop)
        if request.tools:
            body["tools"] = list(request.tools)
        for name, value in request.extra:
            body[name] = json.loads(value)
        req = urllib.request.Request(
            f"{base.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.monotonic()
        data = _post_json(req, timeout)
        wall = time.monotonic() - start
        try:
            choice = data["choices"][0]
            message = choice["message"]
            usage = data.get("usage", {})
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"malformed response: {str(data)[:200]}") from exc
        return ChatResponse(
            text=message.get("content") or "",
            tool_calls=tuple(message.get("tool_calls") or ()),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            wall_s=wall,
            finish_reason=str(choice.get("finish_reason") or ""),
            model_id=str(data.get("model") or ""),
        )

    def agent_run(
        self,
        model: str,
        prompt: str,
        *,
        cwd: Path,
        tools: Sequence[str],
        max_turns: int,
        timeout: float,
        keep_lines: bool = False,
    ) -> ClaudeRun:
        """One Claude Code subject run in ``cwd`` (counted as one ``agent_run``).

        Checks the guard and the daily run cap first, runs the child under the turn cap
        and wall-clock limit, and logs its usage. Raises :class:`ModelCallRefusedError`
        (or :class:`UsageLimitError`) when the run must not count: the child did not report
        the plan login before its output, or the plan refused it or reported paid extra
        usage. ``keep_lines`` keeps the child's raw output in ``run.stream.lines``.
        """
        self.start_agent_run(model)
        cmd = self.claude_agent_command(model, tools, max_turns)
        run = run_claude_stream(
            cmd, prompt, cwd=cwd, timeout=timeout, max_turns=max_turns, keep_lines=keep_lines
        )
        input_tokens, output_tokens = run.stream.usage()
        self.log_usage(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_s=run.wall_s,
            plan_equivalent_usd=run.stream.plan_equivalent_usd(),
            turns=len(run.stream.turn_ids),
        )
        raise_for_stop(run.ended, run.stream)
        return run

    def claude_agent_command(self, model: str, tools: Sequence[str], max_turns: int) -> list[str]:
        """The exact headless command for a Claude Code subject run (recorded in provenance).

        Only the listed built-in tools exist (``--tools``) and only they are allowed
        without a prompt (``--allowedTools`` with ``dontAsk``). The allow rules are bare
        tool names, which match any path: rules scoped to the workspace wait until their
        syntax is confirmed on the CLI version the slice runs (D-050 item 3). The CLI
        documents that ``--restricted`` drops code-running and web tools, confines the file
        tools to the working directory, and ignores user, project, and local settings files
        (managed settings still apply); the smoke run checks the confinement with a canary
        (:func:`noisefloor.claude_arm.confinement_probe`). ``--strict-mcp-config`` loads
        no MCP servers.
        """
        if model not in CLAUDE_MODELS:
            raise ValueError(f"unknown Claude model {model!r}")
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        listed = ",".join(tools)
        return [
            self.claude_bin,
            "-p",
            "--model",
            model,
            "--output-format",
            "stream-json",
            "--verbose",
            "--restricted",
            "--strict-mcp-config",
            "--tools",
            listed,
            "--allowedTools",
            listed,
            "--permission-mode",
            "dontAsk",
            "--no-session-persistence",
            "--max-turns",
            str(max_turns),
        ]

    def claude_command(self, model: str, system_prompt: str) -> list[str]:
        """The exact headless command for a single Claude call (recorded in provenance)."""
        if model not in CLAUDE_MODELS:
            raise ValueError(f"unknown Claude model {model!r}")
        return [
            self.claude_bin,
            "-p",
            "--model",
            model,
            "--output-format",
            "stream-json",
            "--verbose",
            "--restricted",
            "--strict-mcp-config",
            "--tools",
            "",
            "--system-prompt",
            system_prompt,
            "--no-session-persistence",
        ]

    def _claude_single(self, request: ChatRequest, timeout: float) -> ChatResponse:
        system, prompt = claude_prompt(request.messages)
        cmd = self.claude_command(request.model, system or "Answer briefly.")
        with tempfile.TemporaryDirectory(prefix="nf-claude-") as work:
            run = run_claude_stream(cmd, prompt, cwd=Path(work), timeout=timeout)
        raise_for_stop(run.ended, run.stream)
        if run.ended == "wall_clock":
            raise BackendTimeoutError(f"claude did not finish within {timeout:.0f} s")
        return run.stream.response(run.wall_s, run.returncode or 0, run.stderr)


def is_loopback_url(url: str) -> bool:
    """True for a plain-HTTP URL whose host is a loopback name or address, with no userinfo.

    The URL is parsed, not matched as a prefix, so ``http://localhost.example.com``,
    ``http://localhost@host.example`` and ``http://127.0.0.1:80:host.example`` are refused.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        host, _port = parts.hostname, parts.port  # reading the port checks it
    except ValueError:  # an unclosed IPv6 bracket, or a port that is not a number 0 to 65535
        return False
    return (
        parts.scheme == "http"
        and host in LOOPBACK_HOSTS
        and parts.username is None
        and parts.password is None
    )


def _post_json(req: urllib.request.Request, timeout: float) -> Any:
    """POST to a loopback server (no proxy) and decode the JSON reply.

    Raises :class:`ContextLimitError` for llama-server's context-size error,
    :class:`BackendTimeoutError` when the call runs out of time, and
    :class:`BackendError` for any other failure.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = _error_text(exc)
        if exc.code == 400 and _CONTEXT_TEXT.search(detail):
            raise ContextLimitError(f"context limit: {detail[:200]}") from exc
        raise BackendError(f"local backend failed: {exc} {detail[:200]}".strip()) from exc
    except TimeoutError as exc:
        raise BackendTimeoutError(f"local backend timed out after {timeout:.0f} s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise BackendTimeoutError(f"local backend timed out after {timeout:.0f} s") from exc
        raise BackendError(f"local backend failed: {exc}") from exc
    except (OSError, ValueError) as exc:
        raise BackendError(f"local backend failed: {exc}") from exc


def _error_text(exc: urllib.error.HTTPError) -> str:
    """The error body's message (or raw text) of an HTTP error, for classification."""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return ""
    try:
        error = json.loads(raw).get("error", {})
        return f"{error.get('type', '')}: {error.get('message', '')}"
    except (ValueError, AttributeError):
        return raw[:300]


def claude_prompt(messages: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    """The system text and the one prompt for a headless call.

    A single user message is sent as it is. A longer conversation (minimal-agent steps)
    is sent as one prompt with role-tagged turns, oldest first, because the CLI cannot
    replay earlier assistant turns.
    """
    system = "\n".join(str(m["content"]) for m in messages if m["role"] == "system")
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1 and turns[0]["role"] == "user":
        return system, str(turns[0]["content"])
    parts = ["The conversation so far, oldest first. Write only the assistant's next reply."]
    parts += [f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in turns]
    return system, "\n\n".join(parts)


def _int(value: object) -> int:
    """An integer from a usage field (0 when absent or not a number)."""
    if isinstance(value, int | float):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return 0


# Events that carry model output, tool results, or plan usage: none may come before init.
OUTPUT_EVENTS = frozenset({"assistant", "user", "result", "rate_limit_event", "stream_event"})


@dataclass
class ClaudeStream:
    """Incremental reader of headless Claude Code stream-json output.

    :meth:`feed` returns a stop reason when the child must be stopped at once:
    ``api_key_source`` (the child did not report the plan login: an init event whose
    ``apiKeySource`` is anything but exactly ``none``, a missing one included, or output
    before any init event; other system events may come before init), ``usage_limit``
    (the plan refused requests), ``overage`` (paid extra usage in use), or ``turn_cap``
    (more distinct assistant turns than ``max_turns``). With ``lines`` set to a list, every
    raw output line is appended to it.
    """

    max_turns: int | None = None
    init: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    rate_limit: dict[str, Any] = field(default_factory=dict)
    text_parts: list[str] = field(default_factory=list)
    turn_ids: list[str] = field(default_factory=list)
    tool_uses: int = 0
    turn_usage: dict[str, dict[str, Any]] = field(default_factory=dict)
    lines: list[str] | None = None

    def feed(self, line: str) -> str:
        """Read one output line; returns a stop reason, or "" to keep going."""
        if self.lines is not None:
            self.lines.append(line)
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if not isinstance(event, dict):
            return ""
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            self.init = event
            return "" if event.get("apiKeySource") == "none" else "api_key_source"
        if isinstance(kind, str) and kind in OUTPUT_EVENTS and not self.init:
            return "api_key_source"
        if kind == "rate_limit_event":
            return self._rate_limit(event.get("rate_limit_info"))
        if kind == "assistant":
            return self._assistant(event.get("message"))
        if kind == "result":
            self.result = event
        return ""

    def _rate_limit(self, info: object) -> str:
        self.rate_limit = dict(info) if isinstance(info, dict) else {}
        if self.rate_limit.get("isUsingOverage") or self.rate_limit.get("overageInUse"):
            return "overage"
        return "usage_limit" if self.rate_limit.get("status") == "rejected" else ""

    def _assistant(self, message: object) -> str:
        if not isinstance(message, dict):
            return ""
        turn = str(message.get("id") or f"turn-{len(self.turn_ids)}")
        if turn not in self.turn_ids:
            self.turn_ids.append(turn)
        if isinstance(message.get("usage"), dict):
            self.turn_usage[turn] = message["usage"]
        for block in message.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                self.text_parts.append(str(block.get("text", "")))
            elif isinstance(block, dict) and block.get("type") == "tool_use":
                self.tool_uses += 1
        if self.max_turns is not None and len(self.turn_ids) > self.max_turns:
            return "turn_cap"
        return ""

    def usage(self) -> tuple[int, int]:
        """Input tokens (including cache reads and writes) and output tokens."""
        totals = (self.result or {}).get("usage")
        rows = [totals] if isinstance(totals, dict) else list(self.turn_usage.values())
        names = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        inputs = sum(_int(row.get(name)) for row in rows for name in names)
        return inputs, sum(_int(row.get("output_tokens")) for row in rows)

    def plan_equivalent_usd(self) -> float:
        """The child's ``total_cost_usd`` (an API-price estimate, never cash)."""
        try:
            return float((self.result or {}).get("total_cost_usd") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def limit_message(self) -> str:
        """The error text if the run ended on a plan limit, else ""."""
        result = self.result or {}
        text = str(result.get("result") or "".join(self.text_parts))
        return text if result.get("is_error") and LIMIT_TEXT.search(text) else ""

    def response(self, wall_s: float, returncode: int = 0, stderr: str = "") -> ChatResponse:
        """The single-call response; raises if the call did not succeed."""
        if self.result is None:
            raise BackendError(f"claude returned no result (exit {returncode}): {stderr[-300:]}")
        limit = self.limit_message()
        if limit:
            raise UsageLimitError(f"plan usage limit: {limit[:200]}", _reset_epoch(limit))
        text = str(self.result.get("result") or "".join(self.text_parts))
        if self.result.get("is_error"):
            raise BackendError(f"claude reported an error: {text[:300]}")
        input_tokens, output_tokens = self.usage()
        return ChatResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_s=wall_s,
            finish_reason=str(self.result.get("subtype", "")),
            plan_equivalent_usd=self.plan_equivalent_usd(),
            model_id=str(self.init.get("model") or ""),
            cli_version=str(self.init.get("claude_code_version") or ""),
        )


def _reset_epoch(text: str) -> int | None:
    match = re.search(r"\|(\d{9,11})\b", text)
    return int(match.group(1)) if match else None


def raise_for_stop(reason: str, stream: ClaudeStream) -> None:
    """Raise the refusal that a stop reason (or a plan-limit result) means; else return."""
    if reason == "api_key_source":
        if not stream.init:
            raise ModelCallRefusedError(
                "billing guard: the child's output began before its init event, so its login "
                "is unknown; add to Needs Raj"
            )
        source = stream.init.get("apiKeySource")
        raise ModelCallRefusedError(
            f"billing guard: the child reported API key source {source!r}, not the plan "
            "login ('none'); add to Needs Raj"
        )
    if reason in ("usage_limit", "overage"):
        what = "paid extra usage in use" if reason == "overage" else "plan usage limit reached"
        resets = stream.rate_limit.get("resetsAt")
        raise UsageLimitError(f"{what}; stop launching Claude runs", _int(resets) or None)
    limit = stream.limit_message()
    if limit:
        raise UsageLimitError(f"plan usage limit: {limit[:200]}", _reset_epoch(limit))


@dataclass
class ClaudeRun:
    """A Claude child that finished or was stopped.

    ``ended`` is ``exit`` when the child ended by itself, else the stop reason
    (``wall_clock`` or one of :class:`ClaudeStream`'s).
    """

    stream: ClaudeStream
    ended: str
    returncode: int | None
    stderr: str
    wall_s: float
    command: list[str]


def _write_stdin(pipe: IO[str], text: str) -> None:
    try:
        pipe.write(text)
        pipe.close()
    except (BrokenPipeError, OSError, ValueError):
        pass


def _pump(pipe: IO[str], lines: queue.Queue[str | None]) -> None:
    try:
        for line in pipe:
            lines.put(line)
    except (OSError, ValueError):
        pass
    lines.put(None)


def _stop(proc: subprocess.Popen[str]) -> None:
    """Stop the child and anything it started (it leads its own process group)."""
    for sig, wait in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run_claude_stream(
    cmd: Sequence[str],
    prompt: str,
    *,
    cwd: Path,
    timeout: float,
    max_turns: int | None = None,
    env: Mapping[str, str] | None = None,
    keep_lines: bool = False,
) -> ClaudeRun:
    """Run a Claude child in ``cwd`` with ``prompt`` on stdin, reading its stream as it goes.

    The child is stopped as soon as :class:`ClaudeStream` reports a stop reason or the
    wall-clock limit passes. Raises :class:`BackendError` if it cannot be started.
    ``keep_lines`` keeps every raw output line in ``stream.lines``.
    """
    stream = ClaudeStream(max_turns=max_turns, lines=[] if keep_lines else None)
    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=dict(claude_child_env() if env is None else env),
            start_new_session=True,
        )
    except OSError as exc:
        raise BackendError(f"claude failed to run: {exc}") from exc
    if proc.stdin is None or proc.stdout is None or proc.stderr is None:  # pragma: no cover
        raise BackendError("claude pipes are missing")
    lines: queue.Queue[str | None] = queue.Queue()
    errors: list[str] = []
    stderr_pipe = proc.stderr
    pumps = [
        threading.Thread(target=_pump, args=(proc.stdout, lines), daemon=True),
        threading.Thread(target=lambda: errors.append(stderr_pipe.read()), daemon=True),
    ]
    threading.Thread(target=_write_stdin, args=(proc.stdin, prompt), daemon=True).start()
    for pump in pumps:
        pump.start()
    ended = "exit"
    deadline = start + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            ended = "wall_clock"
            break
        try:
            line = lines.get(timeout=min(remaining, 0.5))
        except queue.Empty:
            continue
        if line is None:
            break
        reason = stream.feed(line)
        if reason:
            ended = reason
            break
    if ended != "exit":
        _stop(proc)
    try:
        returncode: int | None = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:  # pragma: no cover - the child ignores its closed pipes
        _stop(proc)
        returncode = proc.poll()
    for pump in pumps:
        pump.join(timeout=5)
    return ClaudeRun(
        stream=stream,
        ended=ended,
        returncode=returncode,
        stderr="".join(errors)[-2000:],
        wall_s=time.monotonic() - start,
        command=list(cmd),
    )


def parse_stream_json(
    lines: Sequence[str], wall_s: float, returncode: int = 0, stderr: str = ""
) -> ChatResponse:
    """Parse complete headless Claude Code stream-json output into a single-call response."""
    stream = ClaudeStream()
    for line in lines:
        reason = stream.feed(line)
        if reason:
            raise_for_stop(reason, stream)
    return stream.response(wall_s, returncode, stderr)
