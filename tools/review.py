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

The review cap (D-007, D-068, D-069, D-070, D-071). Reviews by the subagent count against
`claude_review_runs_per_day`, one a UTC day at cap_share 0.2. Before it starts the subagent, the
main session runs `--log-run LABEL`, which appends a review run to the usage ledger or refuses
(exit 1) once the day's cap is used, and commits that line; the subagent reviews that commit.
The subagent's first step, `--check-run`, only reads: it stops the review unless HEAD logs a
review run on the current UTC day that no review dated that day has used, and the ledgers on disk
and in the index are the ones HEAD holds. Every review, BLOCK or SHIP, is committed before the
next run. A review is current only if its reviewed commit logs a review run on the review's UTC
day and the reviews dated that day, each counted once by its content, outnumber neither those
runs nor the daily cap. Nothing here can stop a run that skips these steps, and it is caught
afterwards only if its review is committed, truthfully dated, and on the UTC day of the review
being validated, and that day's reviews then outnumber its logged runs or the cap; a run on
another day, or one whose review is never committed, escapes.

latest.json schema::

    {"reviewed_commit": "<sha>", "verdict": "SHIP" | "BLOCK", "date": "<iso>",
     "reviewer": "<how it ran>",
     "blocking": [{"id": "B1", "title": "...", "where": "file:line or artifact",
                   "evidence": "..."}],
     "non_blocking": [{"id": "N1", "title": "..."}]}

The reviewed commit is a full 40-character commit id (a symbolic name such as HEAD would
follow the code instead of pinning it), it may differ from HEAD only in artifacts/review/,
STATUS.md and docs/LOG.md, and its usage ledger logs a review run on the UTC day of ``date``.
Every issue has an id: B or N and a number, or an audit prefix such as REPRO-4 (ISSUE_ID), and
every non-blocking id must open an entry, a list item, in docs/REVIEW_LOG.md.
"""

from __future__ import annotations

import argparse
import fcntl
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
LEDGERS = ("artifacts/usage/ledger.jsonl", "artifacts/usage/ledger-claude.jsonl")
LATEST_PATH = "artifacts/review/latest.json"
FENCE = re.compile(r"[ ]{0,3}(`{3,}|~{3,})(.*)$")
SHA = re.compile(r"[0-9a-f]{40}")
# Review issues are B<n> and N<n>; the audit round's findings carry these prefixes. Gate, study,
# decision, and package names such as G13, E1, TB2, D-068, or P3 are not issue ids (D-069).
ISSUE_ID = re.compile(r"(?:[BN]|(?:CODE|DOCS|ENG|FI|HYG|NEXT|REPRO|SEC|STATS)-)[0-9]+")


def _git(*args: str) -> tuple[int, str]:
    proc = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout.strip()


def drift(reviewed: str, head: str) -> list[str]:
    """Paths changed since the reviewed commit, a moved file under both of its paths.

    ``--no-renames``: without it git lists only a moved file's new path, so a file moved into
    artifacts/review/ would hide that it left the reviewed code (DECISIONS.md D-041). Raises
    RuntimeError if git cannot compute the diff, which must not read as no drift.
    """
    code, diff = _git("diff", "--no-renames", "--name-only", reviewed, head)
    if code != 0:
        raise RuntimeError(f"git diff exited {code}")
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


def outside_code(text: str) -> str:
    """``text`` without HTML comments and fenced code blocks, which render no list item.

    A comment that opens a line starts an HTML block, which runs through the line holding
    ``-->`` (to the end of the text if no line does), and no line of it counts, not even text
    after the comment (D-071). A comment that opens a list item or block quote and does not
    close on its line is treated the same way. Any other comment renders nothing and is
    removed, so ``- <!-- note --> N9`` still opens with N9.
    """
    kept, fence, comment = [], "", False
    for line in text.splitlines():
        if comment:
            comment = "-->" not in line
            continue
        m = FENCE.match(line)
        if fence:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = "" if not m.group(2).strip() else fence
            continue
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
            continue
        block = re.match(r"[ ]{0,3}((?:(?:[-*+]|[0-9]{1,9}[.)])[ \t]+|>[ \t]?)*)<!--", line)
        if block:
            comment = "-->" not in line
            if comment or not block.group(1):
                continue
        kept.append(re.sub(r"<!--.*?-->", "", line))
    return "\n".join(kept)


def id_listed(issue_id: str, text: str) -> bool:
    """True if a list item of ``text`` opens with ``issue_id`` as a whole id.

    N1 is not listed by N10, and a mention elsewhere, or a line in a code block or an HTML
    comment (which renders no list item), is not an entry (D-069). An item is indented at most
    three spaces (G12); a nested item indented four or more is not counted, though Markdown
    renders it as an item.
    """
    pattern = rf"^[ ]{{0,3}}[-*+][ \t]+\**{re.escape(issue_id)}(?![\w-])"
    return bool(issue_id) and re.search(pattern, outside_code(text), flags=re.M) is not None


def review_runs(texts: list[str]) -> dict[str, int]:
    """Review runs per UTC day in ledger texts. Raises ValueError on a line it cannot read."""
    budget = _budget()
    days: dict[str, int] = {}
    for text in texts:
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError(f"ledger line {n} is not an object")
            if entry.get("kind") == "review_run":
                day = budget.utc_day(entry.get("ts"))
                days[day] = days.get(day, 0) + 1
    return days


def ledgers_at(commit: str) -> list[str]:
    """The texts of the usage ledgers committed at ``commit`` (a missing ledger is empty)."""
    texts = []
    for path in LEDGERS:
        code, _ = _git("cat-file", "-e", f"{commit}:{path}")
        if code != 0:
            continue
        code, text = _git("show", f"{commit}:{path}")
        if code != 0:
            raise RuntimeError(f"cannot read {path} at {commit[:12]}")
        texts.append(text)
    return texts


def review_key(data: dict[str, Any]) -> str:
    """A review's identity in the count: its whole content (D-071).

    One review committed twice counts once, and two different reviews count twice, even when
    they name the same commit and date.
    """
    return json.dumps(data, sort_keys=True)


def banked_reviews(commit: str) -> dict[str, str]:
    """The reviews committed in ``commit``'s history: each review's key to its date's UTC day.

    Each version of artifacts/review/latest.json is a review (the main session never edits the
    file), and one committed twice counts once (``review_key``). A version without a readable
    date is skipped.
    """
    code, out = _git("rev-list", "--full-history", commit, "--", LATEST_PATH)
    if code != 0:
        raise RuntimeError(f"cannot list the reviews in the history of {commit[:12]}")
    budget = _budget()
    reviews: dict[str, str] = {}
    for rev in out.split():
        proc = subprocess.run(
            ["git", "show", f"{rev}:{LATEST_PATH}"], cwd=REPO, capture_output=True, check=False
        )
        if proc.returncode != 0:
            continue  # this commit deleted the file
        try:  # bytes that are not UTF-8 still give the version's date (D-071)
            data = json.loads(proc.stdout.decode("utf-8", errors="replace"))
            day = budget.utc_day(data.get("date"))
            reviews[review_key(data)] = day
        except (ValueError, RecursionError, AttributeError):
            continue
    return reviews


def reviews_on(day: str, head: str, current: str | None) -> int:
    """How many reviews are dated ``day``: those committed up to ``head``, and ``current``."""
    reviews = banked_reviews(head)
    if current is not None:
        reviews[current] = day
    return sum(1 for d in reviews.values() if d == day)


def validate(data: Any) -> tuple[str, list[str]]:
    """Return (final verdict line, problems). Problems make the review not current."""
    if not isinstance(data, dict):
        return "REVIEW: STALE", ["latest.json is not a JSON object"]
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
    if code != 0:
        problems.append("cannot read HEAD")
    elif not reviewed:
        problems.append("no reviewed_commit")
    elif not commit_id(reviewed):
        problems.append(f"reviewed_commit {reviewed[:40]!r} is not a full commit id here")
    else:
        if reviewed != head:
            code, _ = _git("merge-base", "--is-ancestor", reviewed, head)
            if code != 0:
                problems.append(f"reviewed commit {reviewed[:12]} is not an ancestor of HEAD")
            else:
                try:
                    changed = drift(reviewed, head)
                except RuntimeError as exc:
                    changed = []
                    problems.append(f"cannot compute the changes since the review: {exc}")
                stray = [
                    p
                    for p in changed
                    if not (p.startswith(ALLOWED_DRIFT[0]) or p in ALLOWED_DRIFT[1:])
                ]
                if stray:
                    problems.append(f"code changed since review: {', '.join(stray[:5])}")
        problems.extend(logged_run_problems(reviewed, data, head))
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


def logged_run_problems(reviewed: str, data: dict[str, Any], head: str) -> list[str]:
    """Problems unless the review's UTC day has a logged run in the reviewed commit for it.

    The reviewed commit's ledgers must log a review run on that day, and the reviews dated that
    day, the committed ones up to ``head`` and this one, must outnumber neither those runs nor
    the daily cap, so one logged run covers one review (D-069, D-070, D-071).
    """
    date = data.get("date")
    try:
        day = _budget().utc_day(date)
    except ValueError:
        return [f"review date {date!r} is not a readable timestamp"]
    try:
        runs = review_runs(ledgers_at(reviewed)).get(day, 0)
        used = reviews_on(day, head, review_key(data))
        cap = review_cap(env=False)
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        return [f"cannot read the usage ledger, the banked reviews, or the review cap: {exc}"]
    if not runs:
        return [f"the reviewed commit logs no review run on {day} (D-069)"]
    allowed = min(runs, cap)
    if used > allowed:
        return [
            f"{used} reviews are dated {day}, more than the {allowed} review runs the reviewed "
            f"commit logs that day within the daily cap of {cap} (D-070, D-071)"
        ]
    return []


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


def review_cap(env: bool = True) -> int:
    """budget.toml's ``claude_review_runs_per_day`` times the effective cap_share, rounded down.

    ``env=False`` leaves out the CAP_SHARE environment variable, which lowers the caps for one
    session's runs and does not change how many reviews a past day may have (D-071).
    """
    budget = _budget()
    caps = budget.load_caps(REPO / "budget.toml")
    share = budget.cap_share(caps, os.environ.get("CAP_SHARE") if env else None)
    return int(budget.effective_caps(caps, share)["claude_review_runs_per_day"])


def log_run(label: str, now: datetime | None = None) -> tuple[bool, str]:
    """Log a review run in the usage ledger, unless the day's review cap is already used.

    The day is the UTC day, and both ledgers count, as in `make budget`. The ledger stays locked
    from the count to the append, so two calls at once in one working tree cannot both pass a cap
    of one; another worktree or clone has its own ledger, and its runs count only once its ledger
    is merged (D-069). Run by the main session before it starts the reviewer; commit the line it
    appends.
    """
    if not label.strip():
        return False, "REVIEW-RUN: REFUSED (no label)"
    cap = review_cap()
    when = (now or datetime.now(UTC)).astimezone(UTC)
    day = when.date().isoformat()
    usage = REPO / "artifacts" / "usage"
    usage.mkdir(parents=True, exist_ok=True)
    claude = usage / "ledger-claude.jsonl"
    with (usage / "ledger.jsonl").open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)  # released when the file closes
        fh.seek(0)
        own = fh.read()
        used = review_runs([own, claude.read_text() if claude.exists() else ""]).get(day, 0)
        if used >= cap:
            return False, f"REVIEW-RUN: REFUSED ({used} of {cap} review runs logged on {day})"
        entry = {
            "backend": "claude",
            "cached": False,
            "cash_usd": 0,
            "kind": "review_run",
            "label": label.strip(),
            "ts": when.isoformat(timespec="seconds"),
        }
        if own and not own.endswith("\n"):
            fh.write("\n")
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return True, f"REVIEW-RUN: LOGGED ({used + 1} of {cap} on {day})"


def ledgers_match_head() -> bool:
    """True if each ledger, on disk and in the index, is byte for byte the one HEAD holds."""
    code, _ = _git("diff", "--cached", "--quiet", "HEAD", "--", *LEDGERS)
    if code != 0:
        return False
    for path in LEDGERS:
        disk = REPO / path
        committed = subprocess.run(
            ["git", "show", f"HEAD:{path}"], cwd=REPO, capture_output=True, check=False
        )
        if committed.returncode != 0:  # HEAD holds no such ledger
            if disk.exists():
                return False
        elif not disk.exists() or disk.read_bytes() != committed.stdout:
            return False
    return True


def worktree_review() -> tuple[str, str] | None:
    """The working tree's latest.json as (its ``review_key``, its UTC day), if it has a date."""
    try:
        data = json.loads((REPO / LATEST_PATH).read_text())
        return review_key(data), _budget().utc_day(data.get("date"))
    except (OSError, ValueError, RecursionError, AttributeError):
        return None


def check_run(now: datetime | None = None) -> tuple[bool, str]:
    """The reviewer's first step, read-only: HEAD logs an unused review run today, within the cap.

    Refuses while a ledger on disk or in the index differs from HEAD's, because a review of HEAD
    covers only what HEAD holds, and the run must be in the commit the review names. A run is
    used once a review is dated on its day: the committed reviews, and an uncommitted
    latest.json, count against the runs HEAD logs that day (D-070).
    """
    day = (now or datetime.now(UTC)).astimezone(UTC).date().isoformat()
    if not ledgers_match_head():
        return False, "REVIEW-RUN: NOT LOGGED (the usage ledger has a change HEAD does not hold)"
    code, head = _git("rev-parse", "HEAD")
    if code != 0:
        return False, "REVIEW-RUN: NOT LOGGED (cannot read HEAD)"
    runs = review_runs(ledgers_at(head)).get(day, 0)
    cap = review_cap()
    if runs == 0:
        return False, f"REVIEW-RUN: NOT LOGGED (HEAD logs no review run on {day})"
    if runs > cap:
        return False, f"REVIEW-RUN: NOT LOGGED ({runs} review runs on {day}, over the cap of {cap})"
    pending = worktree_review()
    used = reviews_on(day, head, pending[0] if pending and pending[1] == day else None)
    if used >= runs:
        return False, (
            f"REVIEW-RUN: NOT LOGGED ({used} reviews dated {day} already use the {runs} review "
            "runs HEAD logs that day; commit each review and log a new run)"
        )
    return True, f"REVIEW-RUN: LOGGED AT HEAD ({runs} of {cap} on {day})"


def headless_available() -> tuple[bool, str]:
    """Whether the headless reviewer path can run here, and why not."""
    doctor = _doctor()
    guard = doctor.billing_guard_findings()
    if guard:
        return False, "billing guard tripped by " + ", ".join(guard)
    if importlib.util.find_spec("noisefloor.client") is None:
        return False, "client wrapper (noisefloor.client) not built yet"
    return True, ""


def print_review(data: Any, verdict_line: str, problems: list[str]) -> None:
    info = data if isinstance(data, dict) else {}
    non_blocking = info.get("non_blocking")
    blocking = info.get("blocking")
    count = len(non_blocking) if isinstance(non_blocking, list) else 0
    print(f"reviewed_commit: {info.get('reviewed_commit')}")
    print(f"reviewer: {info.get('reviewer')}  date: {info.get('date')}")
    print(f"non-blocking issues: {count} (docs/REVIEW_LOG.md)")
    for problem in problems:
        print(f"problem: {problem}")
    for i, issue in enumerate(blocking if isinstance(blocking, list) else [], 1):
        if not isinstance(issue, dict):
            print(f"{i}. {issue!r}")
            continue
        print(f"{i}. [{issue.get('id')}] {issue.get('title')} ({issue.get('where')})")
        print(f"   evidence: {issue.get('evidence')}")
    print(verdict_line)


def main(argv: list[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):  # print any text in latest.json, even a lone surrogate
        reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="validate and print only")
    parser.add_argument(
        "--log-run",
        metavar="LABEL",
        help="log a review run in the usage ledger, or exit 1 if the day's review cap is used",
    )
    parser.add_argument(
        "--check-run",
        action="store_true",
        help="the reviewer's first step: exit 1 unless HEAD logs an unused review run today",
    )
    args = parser.parse_args(argv)
    if args.log_run is not None or args.check_run:
        try:
            ok, line = log_run(args.log_run) if args.log_run is not None else check_run()
        except Exception as exc:  # fail closed: an unreadable ledger or setting refuses the run
            ok, line = False, f"REVIEW-RUN: REFUSED ({type(exc).__name__}: {exc})"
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
    try:
        data = json.loads(LATEST.read_text())
    except (OSError, ValueError, RecursionError) as exc:
        print(f"problem: cannot read artifacts/review/latest.json as JSON ({type(exc).__name__})")
        print("REVIEW: STALE")
        return 1
    try:
        verdict_line, problems = validate(data)
        print_review(data, verdict_line, problems)
    except Exception as exc:  # fail closed: whatever latest.json holds, end with a verdict line
        print(f"problem: cannot validate the review ({type(exc).__name__}: {exc})")
        print("REVIEW: STALE")
        return 1
    return 0 if verdict_line == "REVIEW: SHIP" else 1


if __name__ == "__main__":
    sys.exit(main())
