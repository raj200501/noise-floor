import json
import stat
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from noisefloor import client as cl
from noisefloor.client import (
    BackendError,
    ChatRequest,
    ClaudeStream,
    Client,
    Ledger,
    ModelCallRefusedError,
    billing_guard_findings,
    claude_child_env,
    effective_caps,
    parse_stream_json,
    raise_for_stop,
)

# A synthetic settings value: the guard must name what it finds and never print a value.
FAKE_VALUE = "FAKE-VALUE-not-a-secret"
INIT = {"type": "system", "subtype": "init", "model": "claude-fake-1", "apiKeySource": "none"}


class Handler(BaseHTTPRequestHandler):
    hits: ClassVar[list[dict[str, Any]]] = []
    reply: ClassVar[Any] = None

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.hits.append(body)
        payload = (
            Handler.reply
            if Handler.reply is not None
            else {
                "choices": [
                    {
                        "message": {"content": "hello", "tool_calls": [{"id": "1"}]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }
        )
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    Handler.hits.clear()
    Handler.reply = None
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture
def no_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(cl.os.environ):
        if name.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("NOISEFLOOR_NO_MODELS", raising=False)
    monkeypatch.setattr(cl, "billing_guard_findings", lambda: [])


def make_client(tmp_path: Path, base: str = "", **caps: int) -> Client:
    defaults = {
        "claude_agent_runs_per_day": 6,
        "claude_single_calls_per_day": 2,
        "claude_review_runs_per_day": 1,
    }
    return Client(
        ledger=Ledger(tmp_path / "ledger.jsonl"),
        cache_dir=tmp_path / "cache",
        caps={**defaults, **caps},
        base_urls={"*": base} if base else {},
    )


def req(**kw: Any) -> ChatRequest:
    base = {
        "backend": "openai-local",
        "model": "qwen",
        "messages": ({"role": "user", "content": "hi"},),
        "seed": 1,
    }
    return ChatRequest(**{**base, **kw})


def test_local_call_cache_and_ledger(tmp_path: Path, server: str, no_guard: None) -> None:
    c = make_client(tmp_path, server)
    first = c.chat(req(stop=("X",), tools=({"type": "function"},)))
    assert first.text == "hello" and first.tool_calls == ({"id": "1"},) and not first.cached
    assert (first.input_tokens, first.output_tokens, first.finish_reason) == (7, 3, "stop")
    assert Handler.hits[0]["seed"] == 1 and Handler.hits[0]["stop"] == ["X"]
    second = c.chat(req(stop=("X",), tools=({"type": "function"},)))
    assert second.cached and second.text == "hello" and len(Handler.hits) == 1
    c.chat(req(seed=2))
    assert len(Handler.hits) == 2
    entries = c.ledger.entries()
    assert [e["cached"] for e in entries] == [False, True, False]
    assert all(e["cash_usd"] == 0 and e["kind"] == "local" for e in entries)


def test_local_errors(tmp_path: Path, server: str, no_guard: None) -> None:
    with pytest.raises(BackendError, match="no base URL"):
        make_client(tmp_path).chat(req())
    remote = Client(
        ledger=Ledger(tmp_path / "l"),
        cache_dir=tmp_path / "c",
        caps={},
        base_urls={"qwen": "https://example.com"},
    )
    with pytest.raises(ModelCallRefusedError, match="loopback"):
        remote.chat(req())
    Handler.reply = {"nope": 1}
    with pytest.raises(BackendError, match="malformed"):
        make_client(tmp_path, server).chat(req(seed=5))
    Handler.reply = b"not json"
    with pytest.raises(BackendError, match="local backend failed"):
        make_client(tmp_path, server).chat(req(seed=6))
    dead = make_client(tmp_path, "http://127.0.0.1:9")
    with pytest.raises(BackendError):
        dead.chat(req(seed=7), timeout=2)
    with pytest.raises(ValueError, match="unknown backend"):
        make_client(tmp_path, server).chat(req(backend="carrier-pigeon"))


def test_kill_switch(tmp_path: Path, server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOISEFLOOR_NO_MODELS", "1")
    with pytest.raises(ModelCallRefusedError, match="disabled"):
        make_client(tmp_path, server).chat(req())


def test_claude_refused_when_guard_tripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOISEFLOOR_NO_MODELS", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://x")
    with pytest.raises(ModelCallRefusedError, match="billing guard"):
        make_client(tmp_path).chat(req(backend="claude", model="haiku"), kind="single_call")


def fake_claude(tmp_path: Path, events: list[dict[str, Any]]) -> str:
    script = tmp_path / "claude"
    lines = "\n".join(json.dumps(e) for e in events)
    script.write_text(f"#!/bin/sh\ncat > /dev/null\ncat <<'EOF'\n{lines}\nnot json\nEOF\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_claude_single_call_and_caps(tmp_path: Path, no_guard: None) -> None:
    events = [
        INIT,
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "4"}]}},
        {
            "type": "result",
            "subtype": "success",
            "result": "4",
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    ]
    c = make_client(tmp_path)
    c.claude_bin = fake_claude(tmp_path, events)
    messages = ({"role": "system", "content": "math"}, {"role": "user", "content": "2+2"})
    out = c.chat(req(backend="claude", model="haiku", messages=messages), kind="single_call")
    assert out.text == "4" and out.plan_equivalent_usd == 0.01 and out.input_tokens == 10
    entry = c.ledger.entries()[-1]
    assert entry["plan_equivalent_usd"] == 0.01 and entry["cash_usd"] == 0
    c.chat(req(backend="claude", model="haiku", messages=messages, seed=2), kind="single_call")
    with pytest.raises(ModelCallRefusedError, match="daily cap"):
        c.chat(req(backend="claude", model="haiku", seed=3), kind="single_call")
    with pytest.raises(ModelCallRefusedError, match="unknown Claude call kind"):
        c.chat(req(backend="claude", model="haiku", seed=4), kind="banter")
    cmd = c.claude_command("haiku", "sp")
    assert "--bare" not in cmd and "--restricted" in cmd and "--strict-mcp-config" in cmd
    with pytest.raises(ValueError):
        c.claude_command("gpt", "sp")


def test_claude_backend_failures(tmp_path: Path, no_guard: None) -> None:
    c = make_client(tmp_path)
    c.claude_bin = str(tmp_path / "missing-claude")
    with pytest.raises(BackendError, match="failed to run"):
        c.chat(req(backend="claude", model="haiku"), kind="single_call")


def test_parse_stream_json_variants() -> None:
    text = [
        json.dumps(INIT),
        json.dumps(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "a"}, {"type": "tool_use"}]},
            }
        ),
        json.dumps({"type": "result", "result": "", "usage": {}}),
    ]
    assert parse_stream_json(text, 1.0).text == "a"
    with pytest.raises(BackendError, match="no result"):
        parse_stream_json(["", "garbage"], 1.0, 1, "boom")
    error = json.dumps({"type": "result", "is_error": True, "result": "x"})
    with pytest.raises(BackendError, match="error"):
        parse_stream_json([json.dumps(INIT), error], 1)
    with pytest.raises(ModelCallRefusedError, match="before its init event"):
        parse_stream_json(text[1:], 1.0)


def test_guard_and_caps_helpers(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"apiKeyHelper": "x"}))
    (tmp_path / "bad.json").write_text("{")
    found = billing_guard_findings(
        {"ANTHROPIC_API_KEY": "k", "CLAUDE_CODE_USE_VERTEX": "1"},
        [settings, tmp_path / "bad.json", tmp_path / "none.json"],
    )
    assert found == ["ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_VERTEX", f"apiKeyHelper in {settings}"]
    assert isinstance(billing_guard_findings({}), list)
    budget = tmp_path / "budget.toml"
    budget.write_text(
        "cash_usd = 0\nclaude_agent_runs_per_day = 30\ndisk_floor_gb = 8\ncap_share = 0.2\n"
    )
    assert effective_caps(budget, {})["claude_agent_runs_per_day"] == 6
    assert effective_caps(budget, {"CAP_SHARE": "0.1"})["claude_agent_runs_per_day"] == 3
    assert effective_caps(budget, {})["disk_floor_gb"] == 8


def test_ledger_count_today(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "l.jsonl")
    assert ledger.entries() == [] and ledger.count_today("agent_run") == 0
    ledger.append({"kind": "agent_run"})
    ledger.append({"kind": "agent_run", "cached": True})
    ledger.append({"kind": "single_call"})
    assert ledger.count_today("agent_run") == 1
    assert ledger.count_today("agent_run", day="1999-01-01") == 0


def write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_guard_flags_settings_env_blocks_and_credential_helpers(tmp_path: Path) -> None:
    a = write_json(tmp_path / "a.json", {"env": {"ANTHROPIC_API_KEY": FAKE_VALUE, "TZ": "UTC"}})
    b = write_json(tmp_path / "b.json", {"env": {"ANTHROPIC_BASE_URL": FAKE_VALUE}})
    c = write_json(
        tmp_path / "c.json", {"env": {"CLAUDE_CODE_USE_BEDROCK": "1", "ANTHROPIC_MODEL": "x"}}
    )
    d = write_json(
        tmp_path / "d.json", {"awsCredentialExport": FAKE_VALUE, "awsAuthRefresh": FAKE_VALUE}
    )
    e = write_json(tmp_path / "e.json", {"gcpAuthRefresh": FAKE_VALUE, "env": ["not", "a", "map"]})
    f = write_json(tmp_path / "f.json", ["not", "a", "map"])
    found = billing_guard_findings({}, [a, b, c, d, e, f, tmp_path / "missing.json"])
    assert found == [
        f"ANTHROPIC_API_KEY in the env block of {a}",
        f"ANTHROPIC_BASE_URL in the env block of {b}",
        f"CLAUDE_CODE_USE_BEDROCK in the env block of {c}",
        f"awsCredentialExport in {d}",
        f"awsAuthRefresh in {d}",
        f"gcpAuthRefresh in {e}",
    ]
    assert FAKE_VALUE not in "\n".join(found)


def test_guard_reads_claude_config_dir_and_managed_drop_ins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, config = tmp_path / "home", tmp_path / "config"
    managed = tmp_path / "etc" / "managed-settings.json"
    for folder in (home, config, managed.parent / "managed-settings.d"):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cl, "REPO", tmp_path / "repo")
    monkeypatch.setattr(cl, "MANAGED_SETTINGS", (managed,))
    assert billing_guard_findings({}) == []
    helper = write_json(config / "settings.json", {"apiKeyHelper": FAKE_VALUE})
    local = write_json(
        config / "settings.local.json", {"env": {"ANTHROPIC_AUTH_TOKEN": FAKE_VALUE}}
    )
    drop_in = write_json(
        managed.parent / "managed-settings.d" / "10-mdm.json",
        {"env": {"CLAUDE_CODE_USE_VERTEX": "1"}},
    )
    on_drop_in = f"CLAUDE_CODE_USE_VERTEX in the env block of {drop_in}"
    assert billing_guard_findings({}) == [on_drop_in]
    found = billing_guard_findings({"CLAUDE_CONFIG_DIR": str(config)})
    assert found == [
        on_drop_in,
        f"apiKeyHelper in {helper}",
        f"ANTHROPIC_AUTH_TOKEN in the env block of {local}",
    ]
    assert FAKE_VALUE not in "\n".join(found)
    # A config directory that is the user one is read once.
    write_json(home / ".claude" / "settings.json", {"apiKeyHelper": FAKE_VALUE})
    twice = billing_guard_findings({"CLAUDE_CONFIG_DIR": str(home / ".claude")})
    assert twice == [f"apiKeyHelper in {home / '.claude' / 'settings.json'}", on_drop_in]


def test_stream_check_fails_closed() -> None:
    assistant = {"type": "assistant", "message": {"content": [{"type": "text", "text": "4"}]}}
    result = {"type": "result", "subtype": "success", "result": "4", "usage": {}}
    rate = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}}
    for early in (assistant, result, rate):
        stream = ClaudeStream()
        assert stream.feed(json.dumps(early)) == "api_key_source"
        with pytest.raises(ModelCallRefusedError, match="before its init event"):
            raise_for_stop("api_key_source", stream)
    bare = {k: v for k, v in INIT.items() if k != "apiKeySource"}
    for source in ({}, {"apiKeySource": None}, {"apiKeySource": "None"}, {"apiKeySource": "x"}):
        stream = ClaudeStream()
        assert stream.feed(json.dumps({**bare, **source})) == "api_key_source"
        with pytest.raises(ModelCallRefusedError, match="API key source"):
            raise_for_stop("api_key_source", stream)
    # Other system events may come first; init need not be the first line.
    hook = {"type": "system", "subtype": "hook_started", "hook_name": "SessionStart"}
    odd = {"type": ["not", "a", "name"]}
    stream = ClaudeStream()
    events = (hook, odd, INIT, assistant, rate, result)
    assert [stream.feed(json.dumps(e)) for e in events] == [""] * len(events)
    lines = [json.dumps(e) for e in (hook, INIT, assistant, result)]
    assert parse_stream_json(lines, 1.0).text == "4"


@pytest.mark.parametrize(
    "base",
    [
        "https://example.com",
        "http://localhost.example.com:8080",
        "http://127.0.0.1.nip.io",
        "https://127.0.0.1",
        "http://user:pw@127.0.0.1",
        "http://localhost@evil.example:80",
        "ftp://127.0.0.1",
        "http://[::1",
        "http://127.0.0.1:80:evil.example",
        "http://127.0.0.1:99999",
    ],
)
def test_local_backend_refuses_urls_off_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_guard: None, base: str
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(cl, "_post_json", lambda request, timeout: sent.append(request.full_url))
    with pytest.raises(ModelCallRefusedError, match="loopback"):
        make_client(tmp_path, base).chat(req())
    assert sent == []


def test_local_backend_accepts_loopback_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_guard: None
) -> None:
    sent: list[str] = []
    reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}

    def post(request: Any, timeout: float) -> Any:
        sent.append(request.full_url)
        return reply

    monkeypatch.setattr(cl, "_post_json", post)
    bases = (
        "http://127.0.0.1:8080/v1",
        "http://localhost:9",
        "http://[::1]:9",
        "http://LOCALHOST:9",
    )
    for n, base in enumerate(bases):
        assert make_client(tmp_path / str(n), base).chat(req(seed=n)).text == "ok"
    assert [url.split("/v1")[0] for url in sent] == [base.split("/v1")[0] for base in bases]


def test_child_env_drops_injected_config_and_credentials_in_any_case() -> None:
    dropped = {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.extraHeader",
        "git_config_value_0": "Authorization: Bearer FAKE-NOT-A-TOKEN",
        "GIT_CONFIG_PARAMETERS": "'core.askpass'='x'",
        "GIT_ASKPASS": "/bin/echo",
        "ssh_askpass": "/bin/echo",
        "ANTHROPIC_CUSTOM_HEADERS": "X-Fake: 1",
        "SENDGRID_APIKEY": "fake",
        "MYSQL_PWD": "fake",
        "dd_app_key": "fake",
        "SSH_PRIVATE_KEY": "fake",
        "github_token": "fake",
        "Gh_Token": "fake",
        "npm_config__authToken": "fake",
        "anthropic_api_key": "fake",  # not the CLI's name, so not a guard name either
        "claude_code_oauth_token": "fake",
        "claudecode": "1",
        "DOCKER_AUTH_CONFIG": "{}",
        "KUBECONFIG": "/k",
        "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE": "/c",
        "DATABASE_URL": "postgres://app:FAKEPASS@db.example:5432/app",
        "REPO_URL": "https://FAKE-TOKEN@git.example/r.git",
        "HTTPS_PROXY": "http://user:FAKEPASS@proxy.example:3128",
    }
    kept = {
        "CLAUDE_CODE_OAUTH_TOKEN": "plan-token",
        "HOME": "/h",
        "LANG": "C.UTF-8",
        "HTTP_PROXY": "http://proxy.example:3128",
        "NO_PROXY": "localhost",
        "CLAUDE_CONFIG_DIR": "/c",
        "GIT_SSL_CAINFO": "/ca.pem",
        "NOTES_URL": "https://example.com/page@2",  # an @ after the host is not userinfo
    }
    assert claude_child_env({**dropped, **kept}) == {**kept, **cl.CHILD_SWITCHES}
