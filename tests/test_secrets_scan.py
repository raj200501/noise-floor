"""Tests for tools/secrets_scan.py: token formats, the env-value rule, and git states.

Every token-shaped value here is synthetic and built at run time by concatenation, because the
scan reads this file too: the committed text never holds a contiguous token.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scan_tests_{name}", TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scan = load("secrets_scan")
ship_check = load("ship_check")


def run(n: int, alphabet: str) -> str:
    """A deterministic run of ``n`` characters from ``alphabet`` (synthetic, never a token)."""
    return (alphabet * (n // len(alphabet) + 1))[:n]


def upper(n: int) -> str:
    return run(n, "EXAMPLE0123456789XYZ")


def letters(n: int) -> str:
    return run(n, "abcdefghijKLMNOPQRST")


def alnum(n: int) -> str:
    return run(n, "a1B2c3D4e5")


def urlsafe(n: int) -> str:
    return run(n, "a1_B2-c3D4")


def base64ish(n: int) -> str:
    return run(n, "a1/B2+c3D4")


def jwt() -> str:
    head = "ey" + "J"
    return f"{head}{urlsafe(24)}.{head}{urlsafe(30)}.{urlsafe(24)}"


# (pattern name, a synthetic value it must catch). Every pattern has at least one case.
CASES: list[tuple[str, Callable[[], str]]] = [
    ("aws-access-key", lambda: "AK" + "IA" + upper(16)),
    ("aws-sts-key", lambda: "AS" + "IA" + upper(16)),
    ("aws-secret-key", lambda: "AWS_SECRET" + "_ACCESS_KEY=" + base64ish(40)),
    ("aws-secret-key", lambda: "aws_secret" + "_access_key: " + base64ish(40)),
    ("github-token", lambda: "gh" + "p_" + alnum(36)),
    ("github-pat", lambda: "github" + "_pat_" + urlsafe(70).replace("-", "_")),
    ("anthropic-key", lambda: "sk-" + "ant-" + urlsafe(30)),
    ("openrouter-key", lambda: "sk-" + "or-v1-" + run(40, "0123456789abcdef")),
    ("openai-key", lambda: "sk-" + alnum(48)),
    ("openai-key-v2", lambda: "sk-" + "proj-" + urlsafe(60)),
    ("openai-key-v2", lambda: "sk-" + "svcacct-" + urlsafe(60)),
    ("openai-key-v2", lambda: "sk-" + "admin-" + urlsafe(60)),
    ("google-api-key", lambda: "AI" + "za" + urlsafe(35)),
    ("google-oauth-token", lambda: "ya" + "29." + urlsafe(40)),
    ("jwt", jwt),
    ("npm-token", lambda: "np" + "m_" + alnum(36)),
    ("gitlab-token", lambda: "gl" + "pat-" + urlsafe(20)),
    ("pypi-token", lambda: "py" + "pi-" + "AgEIcHlwaS5vcmc" + urlsafe(60)),
    ("slack-token", lambda: "xo" + "xb-" + alnum(24)),
    (
        "slack-webhook",
        lambda: (
            "https://hooks." + "slack.com/services/T" + upper(8) + "/B" + upper(8) + "/" + alnum(24)
        ),
    ),
    ("huggingface-token", lambda: "hf" + "_" + letters(34)),
    ("private-key", lambda: "-----BEGIN " + "PRIVATE KEY-----"),
    ("private-key", lambda: "-----BEGIN " + "RSA PRIVATE KEY-----"),
    ("private-key", lambda: "-----BEGIN " + "ENCRYPTED PRIVATE KEY-----"),
    ("bearer-token", lambda: "Authorization: " + "Bearer " + urlsafe(32)),
    ("bearer-token", lambda: '"authorization": ' + '"bearer ' + urlsafe(32) + '"'),
    ("generic-assignment", lambda: 'api_key = "' + alnum(30) + '"'),
    ("generic-unquoted", lambda: "SERVICE_TOKEN" + "=" + alnum(30)),
    ("generic-unquoted", lambda: "export SIGNING_SECRET" + "=" + base64ish(32)),
    ("generic-unquoted", lambda: "DB_PASSWORD" + "=" + urlsafe(24)),
    ("generic-unquoted", lambda: "  my_api_key" + ": " + alnum(28)),
    ("generic-unquoted", lambda: "ACCESS_KEY" + "=" + alnum(24) + "  \r"),
    ("generic-unquoted", lambda: "PRIVATE_KEY" + "=" + base64ish(64)),
]

CLEAN = [
    'token = os.environ["GH_TOKEN"]',
    'headers = {"Authorization": f"Bearer {key}"}',
    "Authorization: Bearer <token>",
    'curl -H "Authorization: Bearer $TOKEN"',
    "MAX_TOKENS = 4096",
    "TOKENIZERS_PARALLELISM=false",
    '"content_sha256": "' + "f" * 64 + '"',
    "token: ${{ secrets.GITHUB_TOKEN }}",
    "persist-credentials: false",
    "-----BEGIN " + "PUBLIC KEY-----",
    "api_key = load_key_from_the_environment_now()",
    "token_budget = DEFAULT_TOKEN_BUDGET_FOR_THE_RUNS",
    "password_hint: see the vault entry for this service",
    "SECRET_ENV = (",
    "Google OAuth access tokens, JWTs, npm, GitLab, and PyPI tokens are caught.",
]


@pytest.mark.parametrize(
    ("name", "make"), CASES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CASES)]
)
def test_pattern_catches_its_synthetic_value(name: str, make: Callable[[], str]) -> None:
    value = make()
    assert name in scan.scan_bytes(value.encode(), [])
    # Inside other text, on a line of its own, as a file would hold it.
    assert name in scan.scan_bytes(f"first line\n{value}\nlast line\n".encode(), [])


def test_every_pattern_has_a_case() -> None:
    assert {name for name, _ in CASES} == set(scan.PATTERNS)


@pytest.mark.parametrize("text", CLEAN)
def test_clean_text_stays_clean(text: str) -> None:
    assert scan.scan_bytes(text.encode(), []) == []


def test_no_token_shaped_literal_in_the_scanner_or_this_file() -> None:
    for path in (TOOLS / "secrets_scan.py", Path(__file__)):
        assert scan.scan_bytes(path.read_bytes(), []) == [], path.name


@pytest.mark.parametrize(
    ("name", "secret"),
    [
        ("GH_TOKEN", True),
        ("CLOUDSDK_AUTH_ACCESS_TOKEN", True),
        ("AWS_ACCESS_KEY_ID", True),
        ("AWS_SESSION_TOKEN", True),
        ("MY_SERVICE_API_KEY", True),
        ("OPENAI_APIKEY", True),
        ("DB_PASSWORD", True),
        ("signing_secret", True),
        ("DEPLOY_PRIVATE_KEY", True),
        ("MAX_TOKENS", False),
        ("TOKENIZERS_PARALLELISM", False),
        ("SSH_AUTH_SOCK", False),
        ("PATH", False),
        ("CLAUDE_SESSION_INGRESS_TOKEN_FILE", False),
        ("SSL_CERT_FILE", False),
        ("API_KEY_PATH", False),
    ],
)
def test_secret_name_rule(name: str, secret: bool) -> None:
    assert scan.is_secret_name(name) is secret


def test_env_values_follow_the_name_rule_and_read_token_files(tmp_path: Path) -> None:
    token = "synthetic-" + alnum(24)
    token_file = tmp_path / "token"
    token_file.write_text(token + "\n")
    environ = {
        "MY_SERVICE_TOKEN": "service-" + alnum(20),
        "SHORT_TOKEN": "short",
        "OTHER_API_KEY": "service-" + alnum(20),  # the same value is listed once
        "HOME": "/home/" + alnum(20),
        "SOME_INGRESS_TOKEN_FILE": str(token_file),
        "GONE_TOKEN_FILE": str(tmp_path / "missing"),
        "SSL_CERT_FILE": str(token_file),  # a location, never read
    }
    values = scan.env_secret_values(environ)
    assert sorted(values) == sorted([("service-" + alnum(20)).encode(), token.encode()])


def test_env_value_hit_is_reported_without_the_value() -> None:
    value = b"synthetic-" + alnum(24).encode()
    assert scan.scan_bytes(b"x " + value + b" y", [value]) == ["env-value"]


# --------------------------------------------------------------------------- git states


@pytest.fixture
def git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }.items():
        monkeypatch.setenv(key, value)


def git(cwd: Path, *args: str) -> None:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def two_commit_repo(root: Path, first: str = "one\n") -> Path:
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "notes.txt").write_text(first)
    git(root, "add", "notes.txt")
    git(root, "commit", "-q", "-m", "first")
    (root / "notes.txt").write_text("two\n")
    git(root, "commit", "-q", "-am", "second")
    return root


def test_not_a_git_clone_is_skipped_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "README.md").write_text("a source archive\n")
    assert scan.main(["--root", str(tmp_path)]) == 2
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "SECRETS-SCAN: SKIPPED (not a git clone)"
    assert "needs a git clone" in out[0]


@pytest.mark.usefixtures("git_env")
def test_archive_unpacked_inside_another_repository_is_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Scanning the outer repository's history instead would end CLEAN without reading the
    # project's own files.
    unpacked = two_commit_repo(tmp_path / "outer") / "unpacked"
    unpacked.mkdir()
    (unpacked / "README.md").write_text("a source archive\n")
    assert scan.main(["--root", str(unpacked)]) == 2
    assert capsys.readouterr().out.splitlines()[-1] == "SECRETS-SCAN: SKIPPED (not a git clone)"


@pytest.mark.usefixtures("git_env")
def test_full_clone_is_clean(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = two_commit_repo(tmp_path / "repo")
    assert scan.main(["--root", str(repo)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "SECRETS-SCAN: CLEAN"


@pytest.mark.usefixtures("git_env")
def test_token_removed_from_the_tree_is_found_in_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    token = "gl" + "pat-" + urlsafe(24)
    repo = two_commit_repo(tmp_path / "repo", first=f"key {token}\n")
    assert scan.main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "FINDING gitlab-token: history:notes.txt@" in out
    assert out.splitlines()[-1] == "SECRETS-SCAN: 1 FINDINGS"
    assert token not in out


@pytest.mark.usefixtures("git_env")
def test_shallow_clone_fails_with_the_remedy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    origin = two_commit_repo(tmp_path / "origin")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--depth", "1", origin.as_uri(), str(clone))
    assert scan.main(["--root", str(clone)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "SECRETS-SCAN: INCOMPLETE (shallow clone; run git fetch --unshallow)"
    assert any(line.startswith("warning: history before the shallow boundary") for line in out)


# --------------------------------------------------------------------------- ship-check


def test_ship_check_keeps_the_scans_secrets_from_sub_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NF_SYNTHETIC_SERVICE_TOKEN", "synthetic-" + alnum(24))
    monkeypatch.setenv("NF_SYNTHETIC_TOKEN_FILE", "/nonexistent/token")
    monkeypatch.setenv("NF_SYNTHETIC_SETTING", "kept")
    env = ship_check.clean_env()
    assert "NF_SYNTHETIC_SERVICE_TOKEN" not in env
    assert "NF_SYNTHETIC_TOKEN_FILE" not in env
    assert env["NF_SYNTHETIC_SETTING"] == "kept"
    for name in (*scan.SENSITIVE_ENV, *ship_check.SECRET_ENV):
        assert ship_check.secret_env(name), name
