#!/usr/bin/env python3
"""Secrets scan (`make secrets-scan`; `make ci` runs it too, so CI and prepush scan).

Scans every tracked file in the working tree and every blob reachable from any ref in git
history for credential patterns, and for the literal values of sensitive environment variables
set in this shell: every variable with a secret-like name (``is_secret_name``) and the contents
of each file a ``*_TOKEN_FILE`` variable names. Matches are reported by file and pattern name
only; a matched value is never printed, and neither is a variable's value. The last line is one
of:

* ``SECRETS-SCAN: CLEAN`` (exit 0);
* ``SECRETS-SCAN: <n> FINDINGS`` (exit 1);
* ``SECRETS-SCAN: INCOMPLETE (shallow clone; run git fetch --unshallow)`` (exit 1): nothing
  matched, but history before the shallow boundary is missing, so it was not scanned;
* ``SECRETS-SCAN: SKIPPED (not a git clone)`` (exit 2): the scan reads tracked files and their
  history, so it needs the root of a git clone; a source archive cannot be scanned, even one
  unpacked inside another repository.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Built by concatenation so this file never matches its own patterns. The token formats are the
# ones their issuers document; a test checks each against a synthetic value built at run time.
PATTERNS: dict[str, re.Pattern[bytes]] = {
    "aws-access-key": re.compile(b"AKIA" + rb"[0-9A-Z]{16}"),
    "aws-sts-key": re.compile(b"ASIA" + rb"[0-9A-Z]{16}"),
    "aws-secret-key": re.compile(
        rb"(?i)aws_?secret" + rb"_?access_?key['\"]?[ \t]*[:=][ \t]*['\"]?[A-Za-z0-9/+]{40}"
    ),
    "github-token": re.compile(b"gh" + rb"[pousr]_[A-Za-z0-9]{36,}"),
    "github-pat": re.compile(b"github" + rb"_pat_[A-Za-z0-9_]{60,}"),
    "anthropic-key": re.compile(b"sk-" + rb"ant-[A-Za-z0-9_-]{20,}"),
    "openrouter-key": re.compile(b"sk-" + rb"or-v1-[a-f0-9]{40,}"),
    "openai-key": re.compile(b"sk-" + rb"(?:proj-)?[A-Za-z0-9]{40,}"),
    "openai-key-v2": re.compile(b"sk-" + rb"(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}"),
    "google-api-key": re.compile(b"AI" + rb"za[0-9A-Za-z_-]{35}"),
    "google-oauth-token": re.compile(b"ya29" + rb"\.[0-9A-Za-z_-]{20,}"),
    "jwt": re.compile(b"eyJ" + rb"[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "npm-token": re.compile(b"npm" + rb"_[A-Za-z0-9]{36,}"),
    "gitlab-token": re.compile(b"glpat" + rb"-[A-Za-z0-9_-]{20,}"),
    "pypi-token": re.compile(b"pypi" + rb"-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{50,}"),
    "slack-token": re.compile(b"xox" + rb"[abposr]-[A-Za-z0-9-]{10,}"),
    "slack-webhook": re.compile(
        rb"hooks\.slack" + rb"\.com/services/T[A-Za-z0-9_]+/B[A-Za-z0-9_]+/[A-Za-z0-9_]+"
    ),
    "huggingface-token": re.compile(b"hf" + rb"_[A-Za-z]{34,}"),
    "private-key": re.compile(
        b"-----BEGIN " + rb"(?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY"
    ),
    "bearer-token": re.compile(
        rb"(?i)author" + rb"ization['\"]?[ \t]*[:=][ \t]*['\"]?bearer[ \t]+[A-Za-z0-9._~+/=-]{20,}"
    ),
    "generic-assignment": re.compile(
        rb"(?i)(?:api[_-]?key|secret|access[_-]?token|auth[_-]?token|password)['\"]?\s*[:=]\s*"
        rb"['\"][A-Za-z0-9/+_-]{24,}['\"]"
    ),
    # An unquoted NAME=value or name: value line (shell, .env, YAML) whose value is one token of
    # 24 or more characters. A value of letters and underscores alone is a name in code, not a
    # generated secret, so the value must hold a digit or one of / + ~ = -.
    "generic-unquoted": re.compile(
        rb"(?im)^[ \t]*(?:export[ \t]+)?[A-Za-z0-9_.-]*"
        rb"(?:token|secret|password|passwd|api[_-]?key|access[_-]?key|private[_-]?key)"
        rb"[A-Za-z0-9_.-]*[ \t]*[:=][ \t]*(?=[A-Za-z_]*[0-9/+~=-])[A-Za-z0-9/+_~=-]{24,}"
        rb"[ \t]*\r?$"
    ),
}

# Sensitive variables by name. Any other variable counts too when its name has a secret word
# (is_secret_name); tools/ship_check.py keeps the same variables from its sub-commands.
SENSITIVE_ENV = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "GITHUB_MODELS_TOKEN",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "CLOUDSDK_AUTH_ACCESS_TOKEN",
    "CLAUDE_CODE_MESSAGING_TOKEN",
)
SECRET_WORD = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY)(?:_|$)", re.I
)
TOKEN_FILE = re.compile(r"_TOKEN_FILE$", re.I)
# Names that end like these hold a location, not a secret value.
LOCATION_SUFFIXES = ("_FILE", "_PATH", "_DIR")
MIN_ENV_SECRET_LEN = 16
MAX_TOKEN_FILE_BYTES = 1 << 16
SHALLOW_REMEDY = "shallow clone; run git fetch --unshallow"


def is_secret_name(name: str) -> bool:
    """True for a variable whose value is a secret: a listed name, or a secret word in it.

    A secret word (TOKEN, SECRET, PASSWORD, PASSWD, API_KEY, APIKEY, ACCESS_KEY, PRIVATE_KEY)
    counts when underscores or the ends of the name delimit it, so MAX_TOKENS and
    TOKENIZERS_PARALLELISM do not. A name ending in _FILE, _PATH, or _DIR names a location.
    """
    if name in SENSITIVE_ENV:
        return True
    if name.upper().endswith(LOCATION_SUFFIXES):
        return False
    return SECRET_WORD.search(name) is not None


def is_token_file_name(name: str) -> bool:
    """True for a variable that names a file holding a token (``*_TOKEN_FILE``)."""
    return TOKEN_FILE.search(name) is not None


def scan_bytes(data: bytes, env_values: list[bytes]) -> list[str]:
    """Names of the patterns (or env-value hits) found in `data`."""
    hits = [name for name, pat in PATTERNS.items() if pat.search(data)]
    hits += ["env-value" for value in env_values if value in data]
    return hits


def _token_file(path: str) -> bytes:
    """The bytes of a small token file, or empty if it is missing, large, or unreadable."""
    try:
        file = Path(path)
        if not file.is_file() or file.stat().st_size > MAX_TOKEN_FILE_BYTES:
            return b""
        return file.read_bytes()
    except OSError:
        return b""


def env_secret_values(environ: Mapping[str, str] | None = None) -> list[bytes]:
    """Secret values to search for, each long enough to be meaningful and listed once.

    The values of variables with a secret name, and the contents of the files that
    ``*_TOKEN_FILE`` variables name. Never printed.
    """
    env = os.environ if environ is None else environ
    values: list[bytes] = []
    for name in sorted(env):
        if is_token_file_name(name):
            value = _token_file(env[name]).strip()
        elif is_secret_name(name):
            value = env[name].strip().encode()
        else:
            continue
        if len(value) >= MIN_ENV_SECRET_LEN and value not in values:
            values.append(value)
    return values


def _git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=repo, input=data, capture_output=True, check=True
    ).stdout


def git_state(repo: Path) -> str:
    """``full``, ``shallow``, or ``none``: none unless repo is the top of a git work tree, so a
    source archive unpacked inside another repository is not scanned as that repository."""
    try:
        top = _git(repo, "rev-parse", "--show-toplevel").strip()
        shallow = _git(repo, "rev-parse", "--is-shallow-repository").strip()
    except (OSError, subprocess.CalledProcessError):
        return "none"
    if not top or Path(os.fsdecode(top)).resolve() != repo.resolve():
        return "none"
    return "shallow" if shallow == b"true" else "full"


def history_blobs(repo: Path = REPO) -> list[tuple[str, bytes]]:
    """(label, content) for every blob reachable from any ref."""
    listing = _git(repo, "rev-list", "--objects", "--all").decode().splitlines()
    paths: dict[str, str] = {}
    for line in listing:
        oid, _, path = line.partition(" ")
        paths.setdefault(oid, path)
    if not paths:
        return []
    check = _git(repo, "cat-file", "--batch-check", data="\n".join(paths).encode()).decode()
    blobs = [ln.split()[0] for ln in check.splitlines() if ln.split()[1:2] == ["blob"]]
    raw = _git(repo, "cat-file", "--batch", data="\n".join(blobs).encode())
    out = []
    pos = 0
    while pos < len(raw):
        header_end = raw.index(b"\n", pos)
        oid, _, size = raw[pos:header_end].decode().split()
        start = header_end + 1
        end = start + int(size)
        out.append((f"history:{paths.get(oid, oid)}@{oid[:10]}", raw[start:end]))
        pos = end + 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Scan the repository; with no arguments, the checkout this file is in."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=REPO, help="repository root (default: here)")
    args = parser.parse_args(list(argv) if argv is not None else [])
    repo: Path = args.root
    state = git_state(repo)
    if state == "none":
        print("secrets-scan needs a git clone: it scans tracked files and their history")
        print("SECRETS-SCAN: SKIPPED (not a git clone)")
        return 2
    env_values = env_secret_values()
    findings = []
    tracked = _git(repo, "ls-files", "-z").decode().split("\0")
    for rel in filter(None, tracked):
        path = repo / rel
        if path.is_file():
            findings += [(rel, h) for h in scan_bytes(path.read_bytes(), env_values)]
    blobs = history_blobs(repo)
    for label, content in blobs:
        findings += [(label, h) for h in scan_bytes(content, env_values)]
    for where, what in sorted(set(findings)):
        print(f"FINDING {what}: {where}")
    n_tracked = len([t for t in tracked if t])
    print(
        f"scanned {n_tracked} tracked files and {len(blobs)} history blobs; "
        f"{len(env_values)} env values checked"
    )
    if state == "shallow":
        print(f"warning: history before the shallow boundary was not scanned ({SHALLOW_REMEDY})")
    if findings:
        print(f"SECRETS-SCAN: {len(set(findings))} FINDINGS")
        return 1
    if state == "shallow":
        print(f"SECRETS-SCAN: INCOMPLETE ({SHALLOW_REMEDY})")
        return 1
    print("SECRETS-SCAN: CLEAN")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
