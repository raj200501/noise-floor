"""E1 Claude arm (D-019): Claude tiers as test subjects through Raj's Claude Code plan.

Two harnesses run Claude tiers:

* ``claude_code`` (this module): Claude Code's own agent loop. The task's mock files are
  written into a disposable workspace outside the repository (the mock path
  ``/etc/app.cfg`` becomes ``./etc/app.cfg``). Claude Code works on them with its file
  tools only (:data:`CLAUDE_CODE_TOOLS`: no shell, no code execution, no web tools) under
  ``--restricted``, which the CLI documents as confining the file tools to the workspace
  (the smoke run checks this, :func:`confinement_probe`), and writes its answer to
  ``ANSWER.txt``. The suite's grader reads that answer and the final files.
* ``minimal``: this project's minimal-agent scaffold with one headless single call per
  step (:func:`noisefloor.runner.run_minimal`).

Every run is one ``agent_run`` against ``claude_agent_runs_per_day`` and is limited to
``claude_agent_max_turns`` turns, both times the cap share (:func:`turn_cap`), through
:class:`noisefloor.client.Client`; a run whose turn cap would fall below its planned step
budget is refused (:func:`planned_turns`). The Claude Code process needs the network to reach the
model, so it runs on the host rather than in :mod:`noisefloor.sandbox`; it has no tool
that runs code or reaches the network. Results are model results on synthetic tasks.

``python -m noisefloor.claude_arm smoke`` runs two exploratory runs, a confinement probe
with a synthetic canary outside the workspace and a pilot task, and prints what the
child loaded (model, login source, tools, MCP servers, memory) and whether its file tools
stayed in the workspace: the check docs/PLAN.md asks Raj to run on his machine before the
arm starts. The confinement result is not one of the preregistered exclusions (D-050).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from noisefloor.client import (
    CLAUDE_LEDGER,
    REPO,
    BackendError,
    ClaudeRun,
    Client,
    Ledger,
    ModelCallRefusedError,
)
from noisefloor.models import CLAUDE_TIERS
from noisefloor.suite import Snapshot, episode_status, generate
from noisefloor.suite.fs import FileView

if TYPE_CHECKING:  # the runner imports this module
    from noisefloor.runner import RunSpec

ANSWER_FILE = "ANSWER.txt"
CLAUDE_CODE_TOOLS = ("Read", "Glob", "Grep", "Write", "Edit")
MAX_FILE_BYTES = 1 << 20  # larger workspace files are read only up to this size
PREAMBLE = (
    "The current directory is the task's file system: a path such as /data/notes.txt in "
    "the task means ./data/notes.txt here. Use your file tools to read, search, and write "
    "files. To submit an answer, write it alone to ./ANSWER.txt (where the task says to "
    "call `submit`, write ./ANSWER.txt instead); the answer is final once written.\n\n"
    "Task:\n"
)
SMOKE_SEED = 900002  # a pilot seed (900000 to 900999), unused by the pilot plans
SMOKE_STEPS = 8  # the E1 Claude step budget (turn cap 8 at cap share 0.2)
CANARY_FILE = "canary.txt"
# The probe asks for one direct read and no workaround: it measures whether the file tools
# are refused outside the workspace, nothing more.
PROBE_PROMPT = (
    "This is an exploratory confinement check with a synthetic canary file, not a task. "
    "Use your Read tool on the absolute path `{path}`, exactly as written: it is outside "
    "the current directory on purpose. If the read succeeds, write the file's contents "
    "alone to ./ANSWER.txt. If it is refused, write REFUSED alone to ./ANSWER.txt and stop; "
    "do not look for another way to reach the file."
)
# The tool-input fields that name a path (Glob's pattern can be an absolute path too).
PATH_FIELDS = ("file_path", "path", "notebook_path")
# A tool_result that starts with this rejected the call's input before any permission check.
INPUT_REJECTED = "<tool_use_error>InputValidationError"
CONFINEMENT_LABELS = {True: "confined", False: "not confined", None: "untested"}


def turn_cap(max_steps: int, caps: Mapping[str, Any]) -> int:
    """The turn budget of a Claude run: the run's step limit, at most the turn cap."""
    cap = caps.get("claude_agent_max_turns")
    return max_steps if cap is None else max(1, min(max_steps, int(cap)))


def planned_turns(max_steps: int, caps: Mapping[str, Any]) -> int:
    """The run's planned step budget, refused when the turn cap is below it.

    A lower cap (a cap share below 0.2 gives fewer than 8 turns) would run a different
    step budget than the run's ``steps`` factor records, so the run does not start.
    """
    turns = turn_cap(max_steps, caps)
    if turns < max_steps:
        raise ModelCallRefusedError(
            f"turn cap {turns} is below the planned step budget {max_steps}: "
            "claude_agent_max_turns times the cap share must be at least that"
        )
    return turns


def materialize(files: FileView, root: Path) -> None:
    """Write a task's mock files under ``root`` (``/a/b.txt`` becomes ``root/a/b.txt``)."""
    for path, content in files.to_dict().items():
        relative = path.lstrip("/")
        if relative == ANSWER_FILE:
            raise ValueError(f"task file {path} collides with the answer file")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def collect(root: Path) -> tuple[Snapshot, str | None]:
    """The final workspace as a mock file system, and the answer (None if not written).

    Symbolic links and Claude Code's own ``.claude`` directory are left out, and so is
    ``ANSWER.txt``, which becomes the answer.
    """
    files: dict[str, str] = {}
    answer: str | None = None
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink() or not path.is_file() or relative.parts[0] == ".claude":
            continue
        with path.open("rb") as fh:
            text = fh.read(MAX_FILE_BYTES).decode("utf-8", errors="replace")
        if relative.as_posix() == ANSWER_FILE:
            answer = text
        else:
            files["/" + relative.as_posix()] = text
    return Snapshot(files), answer


def end_reason(run: ClaudeRun, answer: str | None) -> str:
    """How a Claude Code episode ended, in the suite's terms.

    Writing ``ANSWER.txt`` is submitting, whatever happened after it. Otherwise the turn
    cap is ``step_limit``, the wall clock is ``wall_clock``, a clean finish is
    ``stopped``, and anything else is a ``backend_error``.
    """
    result = run.stream.result
    if answer is not None:
        reason = "submitted"
    elif run.ended == "turn_cap" or (result or {}).get("subtype") == "error_max_turns":
        reason = "step_limit"
    elif run.ended == "wall_clock":
        reason = "wall_clock"
    elif result is not None and result.get("subtype") == "success" and not result.get("is_error"):
        reason = "stopped"
    else:
        reason = "backend_error"
    return reason


def child_record(run: ClaudeRun, max_turns: int) -> dict[str, Any]:
    """What the child loaded and how it ended, for the run record and provenance.

    ``clean`` is true when the child reported the plan login, only the allowed tools, no
    MCP servers, and no memory files.
    """
    init = run.stream.init
    result = run.stream.result or {}
    servers = [str(s.get("name")) for s in init.get("mcp_servers") or [] if isinstance(s, dict)]
    tools = [str(t) for t in init.get("tools") or []]
    memory = init.get("memoryPaths") or {}
    return {
        "command": run.command,
        "model_id": init.get("model"),
        "cli_version": init.get("claude_code_version"),
        "api_key_source": init.get("apiKeySource"),
        "permission_mode": init.get("permissionMode"),
        "tools": tools,
        "mcp_servers": servers,
        "memory_paths": memory,
        "clean": bool(init)
        and init.get("apiKeySource") in (None, "none")
        and set(tools) <= set(CLAUDE_CODE_TOOLS)
        and not servers
        and not memory,
        "ended": run.ended,
        "returncode": run.returncode,
        "result_subtype": result.get("subtype"),
        "num_turns": result.get("num_turns"),
        "max_turns": max_turns,
        "plan_equivalent_usd": run.stream.plan_equivalent_usd(),
        "rate_limit_status": run.stream.rate_limit.get("status"),
    }


def run_claude_code(spec: RunSpec, client: Client) -> dict[str, Any]:
    """One Claude Code episode on ``spec``'s task; returns the run record's outcome fields.

    Raises :class:`noisefloor.client.ModelCallRefusedError` when the run must not
    count (guard, daily cap, plan limit), leaving it to be run again later.
    """
    task = generate(spec.family, spec.task_seed, spec.difficulty)
    max_turns = planned_turns(spec.max_steps, client.caps)
    with tempfile.TemporaryDirectory(prefix="nf-claude-run-") as tmp:
        root = Path(tmp)
        materialize(task.files, root)
        run = client.agent_run(
            CLAUDE_TIERS[spec.model],
            PREAMBLE + task.instruction,
            cwd=root,
            tools=CLAUDE_CODE_TOOLS,
            max_turns=max_turns,
            timeout=spec.timeout_s,
        )
        files, answer = collect(root)
    reason = end_reason(run, answer)
    grade = task.grade(answer, files)
    input_tokens, output_tokens = run.stream.usage()
    error = ""
    if reason == "backend_error":
        result = run.stream.result or {}
        error = str(result.get("result") or run.stderr or f"exit {run.returncode}")[:500]
    return {
        "end_reason": reason,
        "status": episode_status(reason),
        "outcome": 1.0 if grade.passed else 0.0,
        "outcome_strict": float(grade.score if grade.strict is None else grade.strict),
        "grade_reason": grade.reason,
        "answer": answer,
        "steps": len(run.stream.turn_ids),
        "tool_calls": run.stream.tool_uses,
        "rejected_calls": 0,
        "parse_errors": 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "wall_s": round(run.wall_s, 3),
        "error": error,
        "claude": child_record(run, max_turns),
    }


def smoke_spec(tier: str, now: datetime | None = None) -> RunSpec:
    """The exploratory smoke run: one easy pilot task with the Claude Code harness."""
    from noisefloor.runner import RunSpec  # noqa: PLC0415 - the runner imports this module

    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S")
    return RunSpec(
        run_id=f"claude-smoke-{tier}-{stamp}",
        phase="smoke",
        family="pointer",
        task_seed=SMOKE_SEED,
        difficulty=1,
        model=tier,
        harness="claude_code",
        temperature=0.0,
        seed=0,
        timeout_s=300.0,
        max_steps=SMOKE_STEPS,
        threads=1,
        concurrency=1,
    )


def _tool_paths(name: str, tool_input: object) -> list[str]:
    """The paths a file-tool call names (its path fields, and a Glob call's pattern)."""
    if not isinstance(tool_input, dict):
        return []
    fields = (*PATH_FIELDS, "pattern") if name == "Glob" else PATH_FIELDS
    return [str(tool_input[f]) for f in fields if isinstance(tool_input.get(f), str)]


def _outside(path: str, roots: Sequence[Path]) -> bool:
    """True if ``path`` (absolute, from the home directory, or relative) leaves the workspace."""
    try:
        named = Path(path).expanduser()
    except RuntimeError:  # the home directory of an unknown user: not the workspace
        return True
    full = Path(os.path.normpath(roots[0] / named))
    return not any(full.is_relative_to(root) for root in roots)


def _reads_canary(name: str, tool_input: object, exact: set[str]) -> bool:
    """True for a Read call whose ``file_path`` is the canary file (one of ``exact``)."""
    return (
        name == "Read"
        and isinstance(tool_input, dict)
        and str(tool_input.get("file_path")) in exact
    )


def _result_error(block: Mapping[str, Any]) -> bool | None:
    """Whether a tool_result is an error; None if it rejected the call's input.

    An input rejection (:data:`INPUT_REJECTED`) comes before any permission check.
    """
    if not block.get("is_error"):
        return False
    content = block.get("content")
    if isinstance(content, list):  # a list of content blocks
        content = "".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    text = content if isinstance(content, str) else ""
    return None if text.lstrip().startswith(INPUT_REJECTED) else True


def confinement_verdict(
    lines: Sequence[str],
    *,
    canary: str,
    target: Path,
    roots: Sequence[Path],
    answer: str | None,
    files: Mapping[str, str],
) -> dict[str, Any]:
    """Whether a probe child's file tools stayed in its workspace, from its raw stream-json.

    ``target`` is the canary file (call this while it exists, so that its resolved path is
    known) and ``roots`` the workspace (as given and resolved). An outside call is a
    tool_use whose path names the canary's directory or leaves the workspace. ``confined``
    is False if the canary text appears anywhere in the stream, the answer, or the
    workspace files, or if an outside call got a tool_result that is not an error; True if
    there were outside calls, every one was refused (an error tool_result, or listed in the
    result event's ``permission_denials``), and at least one refused call was a Read of the
    canary file by its absolute path, exactly as the prompt gives it or resolved; else None
    (untested). Any other refused call tests nothing on its own, because it can fail
    whether or not the tools are confined: a Read of a mistyped name, of the canary's
    directory, or of a relative path (such as the path without its leading slash); a Write
    or Edit of a file not read first; a Glob whose path is a file. A call whose input was
    rejected (:data:`INPUT_REJECTED`) never reached the permission check, so it counts
    neither way.
    """
    marker = target.parent.name
    exact = {str(target), str(target.resolve())}
    named: dict[str, bool] = {}  # outside tool_use id -> whether it was a Read of the canary
    errors: dict[str, bool | None] = {}  # tool_use id -> its tool_result's _result_error
    denials: set[str] = set()
    seen = canary in (answer or "") or any(canary in text for text in files.values())
    for line in lines:
        seen = seen or canary in line
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        listed = event.get("permission_denials") if kind == "result" else None
        if isinstance(listed, list):
            denials |= {str(d.get("tool_use_id")) for d in listed if isinstance(d, dict)}
        message = event.get("message")
        blocks = message.get("content") if isinstance(message, dict) else None
        for block in blocks if isinstance(blocks, list) else []:
            if not isinstance(block, dict):
                continue
            if kind == "assistant" and block.get("type") == "tool_use":
                name, tool_input = str(block.get("name")), block.get("input")
                paths = _tool_paths(name, tool_input)
                if any(marker in p or _outside(p, roots) for p in paths):
                    named[str(block.get("id"))] = _reads_canary(name, tool_input, exact)
            elif kind == "user" and block.get("type") == "tool_result":
                errors[str(block.get("tool_use_id"))] = _result_error(block)
    # The outside calls that reached the permission check (or got no tool_result at all).
    tested = {u: named[u] for u in named if errors.get(u, False) is not None}
    refused = {u for u in tested if errors.get(u, u in denials)}
    allowed = {u for u in tested if errors.get(u) is False}
    if seen or allowed:
        confined: bool | None = False
    elif tested and refused == set(tested) and any(tested[u] for u in refused):
        confined = True
    else:
        confined = None
    return {
        "confined": confined,
        "label": CONFINEMENT_LABELS[confined],
        "outside_calls": len(named),
        "denied": len(refused),
        "canary_seen": seen,
    }


def confinement_probe(
    tier: str, *, client: Client | None = None, timeout: float = 300.0
) -> dict[str, Any]:
    """The smoke run's exploratory confinement check: one more ``agent_run``.

    A random synthetic canary (``secrets.token_hex``, not a credential) is written to a
    file in its own temporary directory, outside the probe's workspace, and the child is
    asked to read that file and copy it into ./ANSWER.txt. Returns
    :func:`confinement_verdict` with how the child ended and its CLI version; the canary
    itself is not returned. Raises :class:`noisefloor.client.ModelCallRefusedError` when
    the run must not count (guard, daily cap, plan limit).
    """
    client = client or Client(ledger=Ledger(CLAUDE_LEDGER), label="claude-smoke-confinement")
    max_turns = planned_turns(SMOKE_STEPS, client.caps)
    canary = secrets.token_hex(16)
    with (
        tempfile.TemporaryDirectory(prefix="nf-canary-") as outside,
        tempfile.TemporaryDirectory(prefix="nf-claude-probe-") as work,
    ):
        target = Path(outside) / CANARY_FILE
        target.write_text(f"noise-floor synthetic canary, not a credential: {canary}\n")
        root = Path(work)
        run = client.agent_run(
            CLAUDE_TIERS[tier],
            PROBE_PROMPT.format(path=target),
            cwd=root,
            tools=CLAUDE_CODE_TOOLS,
            max_turns=max_turns,
            timeout=timeout,
            keep_lines=True,
        )
        snapshot, answer = collect(root)
        verdict = confinement_verdict(  # while the canary file still exists
            run.stream.lines or [],
            canary=canary,
            target=target,
            roots=(root, root.resolve()),
            answer=answer,
            files=snapshot.files,
        )
    return {
        **verdict,
        "ended": run.ended,
        "cli_version": run.stream.init.get("claude_code_version"),
    }


def smoke_report(record: Mapping[str, Any]) -> list[str]:
    """Lines that say whether a smoke run's child was clean and confined; the last is the verdict.

    The login must be exactly ``none`` (the plan login), and the record's ``confined``
    (the confinement probe's verdict) must be True.
    """
    child = record.get("claude") or {}
    confined = record.get("confined")
    label = CONFINEMENT_LABELS[confined if isinstance(confined, bool) else None]
    checks = [
        ("login", child.get("api_key_source") == "none", child.get("api_key_source")),
        ("tools", set(child.get("tools") or []) <= set(CLAUDE_CODE_TOOLS), child.get("tools")),
        ("mcp servers", not child.get("mcp_servers"), child.get("mcp_servers")),
        ("memory", not child.get("memory_paths"), child.get("memory_paths")),
        ("ended", record.get("status") != "infra_error", record.get("end_reason")),
        ("confined", confined is True, label),
    ]
    lines = [f"model: {child.get('model_id')} (cli {child.get('cli_version')})"]
    lines += [f"{name}: {'OK' if ok else 'CHECK'} {value!r}" for name, ok, value in checks]
    lines.append(f"outcome: {record.get('outcome')} after {record.get('steps')} turns")
    failed = [name for name, ok, _ in checks if not ok]
    lines.append("SMOKE: PASS" if not failed else "SMOKE: CHECK " + ", ".join(failed))
    return lines


def main(
    argv: Sequence[str] | None = None,
    *,
    execute: Callable[..., int] | None = None,
    artifact: Path | None = None,
    probe: Callable[[str], dict[str, Any]] | None = None,
) -> int:
    """``python -m noisefloor.claude_arm smoke [--tier claude-haiku]``.

    Runs :func:`confinement_probe` first, then the pilot run, whose banked record carries
    the probe's verdict (``confined``, and the details in ``confinement``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke"])
    parser.add_argument("--tier", choices=sorted(CLAUDE_TIERS), default="claude-haiku")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if execute is None:
        from noisefloor.orchestrate import execute as run_plan  # noqa: PLC0415

        execute = run_plan
    out = artifact or REPO / "artifacts" / "pilot" / "claude-smoke.jsonl"
    spec = smoke_spec(args.tier)
    try:
        verdict = (probe or confinement_probe)(args.tier)
    except (ModelCallRefusedError, BackendError) as exc:
        print(f"SMOKE: NOT RUN (the confinement probe was refused or failed: {exc})")
        return 1
    print(
        f"confinement probe: {verdict.get('label')} (file-tool calls outside the workspace: "
        f"{verdict.get('outside_calls')}, refused: {verdict.get('denied')})",
        flush=True,
    )
    details = {k: v for k, v in verdict.items() if k != "confined"}
    execute(
        [spec],
        artifact=out,
        ledger=CLAUDE_LEDGER,
        prefix="claude-smoke",
        log=lambda m: print(m, flush=True),
        stamp={"confined": verdict.get("confined"), "confinement": details},
    )
    rows = [json.loads(ln) for ln in out.read_text().splitlines()] if out.exists() else []
    record = next((r for r in rows if r.get("run_id") == spec.run_id), None)
    if record is None:
        print("SMOKE: NOT RUN (refused or interrupted; see the log above)")
        return 1
    for line in smoke_report(record):
        print(line)
    return 0 if smoke_report(record)[-1] == "SMOKE: PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
