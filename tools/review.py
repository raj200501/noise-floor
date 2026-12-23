#!/usr/bin/env python3
"""Independent review (`make review`), docs/BUILD_BRIEF.md section 10.1 step 8.

Only the subagent path exists: the `reviewer` subagent (.claude/agents/reviewer.md)
writes artifacts/review/latest.json itself (the main session never edits it), and
this script validates and prints it. A headless path that would run the reviewer
prompt through the client wrapper is not wired; without `--validate` the script
only notes on stderr whether that backend would be usable, then validates the
subagent's review.

`--validate` only validates and prints. The last stdout line is always one of
``REVIEW: SHIP``, ``REVIEW: BLOCK``, ``REVIEW: STALE`` or ``REVIEW: MISSING``.

`--log-run LABEL` is the reviewer subagent's first step: it appends a review run to the usage
ledger, or refuses (exit 1) when the day's cap is used. Reviews by the subagent count against
`claude_review_runs_per_day` like headless ones (one a day at cap_share 0.2, D-007), and
nothing else enforced that cap for them (D-068).

latest.json schema::

    {"reviewed_commit": "<sha>", "verdict": "SHIP" | "BLOCK", "date": "<iso>",
     "reviewer": "<how it ran>",
     "blocking": [{"id": "B1", "title": "...", "where": "file:line or artifact",
                   "evidence": "..."}],
     "non_blocking": [{"id": "N1", "title": "..."}]}

The reviewed commit is a full 40-character commit id (a symbolic name such as HEAD would
follow the code instead of pinning it), and it may differ from HEAD only in artifacts/review/,
STATUS.md and docs/LOG.md. Every issue has an id such as B7, N12 or REPRO-4, and every
non-blocking id must appear in docs/REVIEW_LOG.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
LATEST = REPO / "artifacts" / "review" / "latest.json"
REVIEW_LOG = REPO / "docs" / "REVIEW_LOG.md"
ALLOWED_DRIFT = ("artifacts/review/", "STATUS.md", "docs/LOG.md")
SHA = re.compile(r"[0-9a-f]{40}")
ISSUE_ID = re.compile(r"[A-Z][A-Z-]*[0-9]+")


def _git(*args: str) -> tuple[int, str]:
    proc = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout.strip()


def drift(reviewed: str, head: str) -> list[str]:
    """Paths changed since the reviewed commit, a moved file under both of its paths.

    ``--no-renames``: without it git lists only a moved file's new path, so a file moved into
    artifacts/review/ would hide that it left the reviewed code (DECISIONS.md D-041).
    """
    _, diff = _git("diff", "--no-renames", "--name-only", reviewed, head)
    return [p for p in diff.splitlines() if p]


def commit_id(ref: str) -> bool:
    """True if ``ref`` is a full commit id that names a commit in this repository.

    A symbolic name such as HEAD, a branch, or a short prefix is refused: HEAD is its own
    ancestor and its diff with HEAD is empty, so a review naming it would cover any code (B8).
    """
    if not SHA.fullmatch(ref):
        return False
    code, out = _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    return code == 0 and out == ref


def id_listed(issue_id: str, text: str) -> bool:
    """True if ``issue_id`` appears in ``text`` as a whole id (N1 is not listed by N10)."""
    pattern = rf"(?<![\w-]){re.escape(issue_id)}(?![\w-])"
    return bool(issue_id) and re.search(pattern, text) is not None


def validate(data: dict[str, Any]) -> tuple[str, list[str]]:
    """Return (final verdict line, problems). Problems make the review not current."""
    problems = []
    verdict = data.get("verdict")
    blocking = data.get("blocking")
    if verdict not in ("SHIP", "BLOCK"):
        problems.append(f"verdict is {verdict!r}")
    if not isinstance(blocking, list):
        problems.append("blocking is not a list")
        blocking = []
    if verdict == "SHIP" and blocking:
        problems.append("verdict SHIP with blocking issues")
    for issue in blocking:
        if not isinstance(issue, dict):
            problems.append("blocking issue is not an object")
            continue
        for key in ("id", "title", "where", "evidence"):
            if not issue.get(key):
                problems.append(f"blocking issue lacks {key}")
        if issue.get("id") and not ISSUE_ID.fullmatch(str(issue["id"])):
            problems.append(f"blocking issue id {issue['id']!r} is not an issue id")
    reviewed = str(data.get("reviewed_commit", ""))
    code, head = _git("rev-parse", "HEAD")
    if not reviewed:
        problems.append("no reviewed_commit")
    elif not commit_id(reviewed):
        problems.append(f"reviewed_commit {reviewed[:40]!r} is not a full commit id here")
    elif reviewed != head:
        code, _ = _git("merge-base", "--is-ancestor", reviewed, head)
        if code != 0:
            problems.append(f"reviewed commit {reviewed[:12]} is not an ancestor of HEAD")
        else:
            diff = "\n".join(drift(reviewed, head))
            stray = [
                p
                for p in diff.splitlines()
                if not (p.startswith(ALLOWED_DRIFT[0]) or p in ALLOWED_DRIFT[1:])
            ]
            if stray:
                problems.append(f"code changed since review: {', '.join(stray[:5])}")
    log_text = REVIEW_LOG.read_text() if REVIEW_LOG.exists() else ""
    non_blocking = data.get("non_blocking", [])
    if not isinstance(non_blocking, list):
        problems.append("non_blocking is not a list")
        non_blocking = []
    for issue in non_blocking:
        # An item with no id must not pass as the word "None" in the log (N42).
        issue_id = issue.get("id") if isinstance(issue, dict) else None
        if not isinstance(issue_id, str) or not ISSUE_ID.fullmatch(issue_id):
            problems.append(f"non-blocking issue id {issue_id!r} is not an issue id")
        elif not id_listed(issue_id, log_text):
            problems.append(f"non-blocking {issue_id} not in docs/REVIEW_LOG.md")
    if problems:
        return "REVIEW: STALE", problems
    return f"REVIEW: {verdict}", []


def _doctor() -> Any:
    spec = importlib.util.spec_from_file_location("doctor", REPO / "tools" / "doctor.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _budget() -> Any:
    spec = importlib.util.spec_from_file_location("review_budget", TOOLS / "budget.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def log_run(label: str, now: datetime | None = None) -> tuple[bool, str]:
    """Log a review run in the usage ledger, unless the day's review cap is already used.

    The cap is budget.toml's ``claude_review_runs_per_day`` times the effective cap_share,
    rounded down, and the day is the UTC day; both ledgers count, as in `make budget`.
    """
    if not label.strip():
        return False, "REVIEW-RUN: REFUSED (no label)"
    budget = _budget()
    caps = budget.load_caps(REPO / "budget.toml")
    share = budget.cap_share(caps, os.environ.get("CAP_SHARE"))
    cap = int(budget.effective_caps(caps, share)["claude_review_runs_per_day"])
    when = (now or datetime.now(UTC)).astimezone(UTC)
    day = when.strftime("%Y-%m-%d")
    usage = REPO / "artifacts" / "usage"
    used = [
        entry
        for path in (usage / "ledger.jsonl", usage / "ledger-claude.jsonl")
        for entry in budget.load_ledger(path)
        if entry.get("kind") == "review_run" and str(entry.get("ts", ""))[:10] == day
    ]
    if len(used) >= cap:
        return False, f"REVIEW-RUN: REFUSED ({len(used)} of {cap} review runs logged on {day})"
    entry = {
        "backend": "claude",
        "cached": False,
        "cash_usd": 0,
        "kind": "review_run",
        "label": label.strip(),
        "ts": when.isoformat(timespec="seconds"),
    }
    usage.mkdir(parents=True, exist_ok=True)
    with (usage / "ledger.jsonl").open("a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return True, f"REVIEW-RUN: LOGGED ({len(used) + 1} of {cap} on {day})"


def headless_available() -> tuple[bool, str]:
    """Whether the headless reviewer path can run here, and why not."""
    doctor = _doctor()
    guard = doctor.billing_guard_findings()
    if guard:
        return False, "billing guard tripped by " + ", ".join(guard)
    if importlib.util.find_spec("noisefloor.client") is None:
        return False, "client wrapper (noisefloor.client) not built yet"
    return True, ""


def print_review(data: dict[str, Any], verdict_line: str, problems: list[str]) -> None:
    print(f"reviewed_commit: {data.get('reviewed_commit')}")
    print(f"reviewer: {data.get('reviewer')}  date: {data.get('date')}")
    print(f"non-blocking issues: {len(data.get('non_blocking', []))} (docs/REVIEW_LOG.md)")
    for problem in problems:
        print(f"problem: {problem}")
    for i, issue in enumerate(data.get("blocking", []), 1):
        print(f"{i}. [{issue.get('id')}] {issue.get('title')} ({issue.get('where')})")
        print(f"   evidence: {issue.get('evidence')}")
    print(verdict_line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="validate and print only")
    parser.add_argument(
        "--log-run",
        metavar="LABEL",
        help="log a review run in the usage ledger, or exit 1 if the day's review cap is used",
    )
    args = parser.parse_args(argv)
    if args.log_run is not None:
        ok, line = log_run(args.log_run)
        print(line)
        return 0 if ok else 1
    if not args.validate:
        ok, why = headless_available()
        if ok:
            print("headless review: not wired yet; use the reviewer subagent", file=sys.stderr)
        else:
            print(
                f"headless review unavailable ({why}); validating the subagent review",
                file=sys.stderr,
            )
    if not LATEST.exists():
        print(
            "no artifacts/review/latest.json: run the `reviewer` subagent "
            "(.claude/agents/reviewer.md) to write it"
        )
        print("REVIEW: MISSING")
        return 1
    data = json.loads(LATEST.read_text())
    verdict_line, problems = validate(data)
    print_review(data, verdict_line, problems)
    return 0 if verdict_line == "REVIEW: SHIP" else 1


if __name__ == "__main__":
    sys.exit(main())
