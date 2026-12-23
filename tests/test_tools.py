"""Unit tests for the stdlib-only tools that guard the ship gates."""

import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tools_{name}", TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ship_check = load("ship_check")
secrets_scan = load("secrets_scan")
budget = load("budget")
doctor = load("doctor")


def test_coverage_rule_exact_nominal_passes() -> None:
    ok, cov, _ = ship_check.coverage_rule(1900, 2000, 0.95)
    assert ok and cov == pytest.approx(0.95)


def test_coverage_rule_tolerance_band() -> None:
    # 0.93 observed with R = 2000: MCSE about 0.0057, threshold about 0.9236.
    assert ship_check.coverage_rule(1860, 2000, 0.95)[0]
    assert not ship_check.coverage_rule(1840, 2000, 0.95)[0]


def test_coverage_rule_over_coverage_passes_and_zero_reps_fails() -> None:
    assert ship_check.coverage_rule(2000, 2000, 0.95)[0]
    assert not ship_check.coverage_rule(0, 0, 0.95)[0]


def test_finite_interval() -> None:
    assert ship_check.finite_interval({"estimate": 1, "lo": 0, "hi": 2})
    assert not ship_check.finite_interval({"estimate": 3, "lo": 0, "hi": 2})
    assert not ship_check.finite_interval({"estimate": float("nan"), "lo": 0, "hi": 2})
    assert not ship_check.finite_interval({"lo": 0, "hi": 2})


def test_secrets_patterns_detect_fake_tokens() -> None:
    fake_github = ("gh" + "p_" + "a" * 36).encode()
    fake_anthropic = ("sk-" + "ant-" + "b" * 30).encode()
    fake_assignment = b'api_key = "' + b"c" * 30 + b'"'
    assert "github-token" in secrets_scan.scan_bytes(fake_github, [])
    assert "anthropic-key" in secrets_scan.scan_bytes(fake_anthropic, [])
    assert "generic-assignment" in secrets_scan.scan_bytes(fake_assignment, [])


def test_secrets_scan_env_value_and_clean_text() -> None:
    assert secrets_scan.scan_bytes(b"xx s3cr3t-value-0123456789 yy", [b"s3cr3t-value-0123456789"])
    assert secrets_scan.scan_bytes(b'"content_sha256": "' + b"f" * 64 + b'"', []) == []


CAPS = {
    "cash_usd": 0,
    "claude_agent_runs_per_day": 2,
    "claude_agent_max_turns": 40,
    "claude_single_calls_per_day": 300,
    "claude_review_runs_per_day": 6,
}


def test_budget_ok_and_plan_equivalent_not_cash() -> None:
    entries = [{"ts": "2026-10-23T01:00:00", "kind": "agent_run", "plan_equivalent_usd": 1.5}]
    lines, ok = budget.check(CAPS, entries)
    assert ok and "cash_usd = 0" in lines


def test_budget_daily_cap_and_cash_violations() -> None:
    runs = [{"ts": f"2026-10-23T0{i}:00:00", "kind": "agent_run"} for i in range(3)]
    assert not budget.check(CAPS, runs)[1]
    lines, ok = budget.check(CAPS, [{"ts": "2026-10-23", "kind": "local", "cash_usd": 0.01}])
    assert not ok and "cash_usd = 0" not in lines


def test_budget_turn_cap() -> None:
    entries = [{"ts": "2026-10-23", "kind": "agent_run", "turns": 41}]
    assert not budget.check(CAPS, entries)[1]


def test_budget_reads_turns_where_the_client_logs_them() -> None:
    # The client logs turns on agent_usage rows (its agent_run rows carry none).
    cap = int(CAPS["claude_agent_max_turns"])
    run = {"ts": "2026-10-23", "kind": "agent_run"}

    def usage(turns: int) -> dict[str, object]:
        return {"ts": "2026-10-23", "kind": "agent_usage", "turns": turns}

    lines, ok = budget.check(CAPS, [run, usage(cap)])
    assert ok and f"worst {cap}/{cap} OK" in "\n".join(lines)
    # The stream check stops a child at the first message of a turn over the cap: an overrun.
    assert not budget.check(CAPS, [run, usage(cap + 1)])[1]


FAKE_VALUE = "FAKE-VALUE-not-a-secret"  # synthetic; the doctor never prints a value


@pytest.fixture
def claude_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty home and no repository or managed settings; returns the home directory."""
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(doctor.CLIENT, "REPO", tmp_path / "repo")
    monkeypatch.setattr(doctor.CLIENT, "MANAGED_SETTINGS", ())
    for name in list(doctor.os.environ):
        if name.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_")) or name == "CLAUDE_CONFIG_DIR":
            monkeypatch.delenv(name)
    return home


def test_billing_guard_detects_env(claude_settings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert doctor.billing_guard_findings() == []
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    assert doctor.billing_guard_findings() == ["CLAUDE_CODE_USE_BEDROCK"]
    assert doctor.billing_guard_findings({"ANTHROPIC_API_KEY": "x"}, []) == ["ANTHROPIC_API_KEY"]


def test_doctor_guard_reads_env_blocks_helpers_and_claude_config_dir(
    claude_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from noisefloor import client

    user = claude_settings / ".claude" / "settings.json"
    block = {"ANTHROPIC_API_KEY": FAKE_VALUE, "ANTHROPIC_BASE_URL": FAKE_VALUE}
    user.write_text(
        json.dumps(
            {"awsCredentialExport": FAKE_VALUE, "env": {**block, "CLAUDE_CODE_USE_BEDROCK": "1"}}
        )
    )
    config = tmp_path / "config"
    config.mkdir()
    (config / "settings.json").write_text(json.dumps({"apiKeyHelper": FAKE_VALUE}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    found = doctor.billing_guard_findings()
    assert found == [
        f"awsCredentialExport in {user}",
        f"ANTHROPIC_API_KEY in the env block of {user}",
        f"ANTHROPIC_BASE_URL in the env block of {user}",
        f"CLAUDE_CODE_USE_BEDROCK in the env block of {user}",
        f"apiKeyHelper in {config / 'settings.json'}",
    ]
    assert FAKE_VALUE not in "\n".join(found)
    files = doctor.settings_files()
    assert files[-2:] == [config / "settings.json", config / "settings.local.json"]
    # The doctor runs the client's own check, so the two cannot drift apart.
    assert found == client.billing_guard_findings(doctor.os.environ, files)


def test_routing_findings_names_overrides_and_settings_env_blocks(
    claude_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    assert doctor.routing_findings() == []
    monkeypatch.setenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")  # the billing guard's, not repeated here
    settings = claude_settings / ".claude" / "settings.local.json"
    block = {"ANTHROPIC_BASE_URL": "x", "ANTHROPIC_MODEL": "x", "DISABLE_AUTOUPDATER": "1"}
    settings.write_text(json.dumps({"env": block}))
    assert doctor.routing_findings() == [
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        f"ANTHROPIC_MODEL in the env block of {settings}",
    ]
    assert doctor.billing_guard_findings() == [
        "ANTHROPIC_API_KEY",
        f"ANTHROPIC_BASE_URL in the env block of {settings}",
    ]


def test_client_imports_only_the_standard_library() -> None:
    # tools/doctor.py loads src/noisefloor/client.py by path and runs before `make setup`.
    import ast

    tree = ast.parse((TOOLS.parent / "src" / "noisefloor" / "client.py").read_text())
    names = {
        a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    names |= {
        n.module.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0
    }
    assert names and names <= set(sys.stdlib_module_names) | {"__future__"}


def test_cap_share_is_the_smaller_and_floors_claude_caps() -> None:
    caps = {
        **CAPS,
        "claude_agent_runs_per_day": 30,
        "claude_review_runs_per_day": 6,
        "cap_share": 0.2,
        "disk_floor_gb": 8,
    }
    assert budget.cap_share(caps, None) == pytest.approx(0.2)
    assert budget.cap_share(caps, "0.1") == pytest.approx(0.1)
    assert budget.cap_share(caps, "0.9") == pytest.approx(0.2)
    eff = budget.effective_caps(caps, 0.2)
    assert eff["claude_agent_runs_per_day"] == 6
    assert eff["claude_review_runs_per_day"] == 1
    assert eff["claude_agent_max_turns"] == 8
    assert eff["disk_floor_gb"] == 8


def _ctx(root: Path):
    return ship_check.Ctx(repo=root, clone=root, tmp=root, fast=True, env={}, netns=[])


def test_e0_grids_and_frozen_headline_cells(tmp_path: Path) -> None:
    import json

    pre = tmp_path / "prereg"
    pre.mkdir()
    (pre / "0001-other.md").write_text("# no grid\n")
    (pre / "0003-grid.md").write_text(
        "# 0003\n\nHeadline cells (every interval behind an E2 headline number): `S-a`,\n"
        "`P-b`. Every headline cell must\npass; see `evalstats.validity`.\n\n"
        '```json e0-grid\n[{"cell": "S-a"}]\n```\n'
    )
    (pre / "0005-more.md").write_text(
        "---\namends: 0003\ndate: 2026-11-04\n---\n# 0005\n\n"
        '```json e0-grid\n[{"cell": "G-c"}]\n```\n\n'
        '```json headline\n{"e1 thing": "G-c"}\n```\n'
    )
    (pre / "0006-bad.md").write_text("---\namends: 0001\n---\n")
    files = ["prereg/0001-other.md", "prereg/0003-grid.md", "prereg/0005-more.md"]
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps({"file": f}) + "\n" for f in files))
    ctx = _ctx(tmp_path)
    assert ship_check.amends(ctx, "prereg/0005-more.md") == "0003"
    assert ship_check.amends(ctx, "prereg/0003-grid.md") is None
    grids = ship_check.e0_grids(ctx)
    assert grids == [
        ("prereg/0003-grid.md", "artifacts/e0/coverage.json"),
        ("prereg/0005-more.md", "artifacts/e0/coverage-0005.json"),
    ]
    assert ship_check.frozen_headline_cells(ctx, grids) == {"S-a", "P-b", "G-c"}
    (pre / "0006-bad.md").write_text(
        '---\namends: 0001\n---\n```json e0-grid\n[{"cell": "x"}]\n```\n'
    )
    (pre / "CHAIN.jsonl").write_text(
        "".join(json.dumps({"file": f}) + "\n" for f in [*files, "prereg/0006-bad.md"])
    )
    with pytest.raises(ship_check.GateError, match="does not amend"):
        ship_check.e0_grids(ctx)


def test_prereg_order_needs_full_history(tmp_path: Path) -> None:
    import subprocess

    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "PATH": "/usr/bin:/bin",
    }

    def git(cwd: Path, *args: str) -> None:
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=env)

    src = tmp_path / "src"
    (src / "prereg").mkdir(parents=True)
    git(src, "init", "-q")
    (src / "prereg" / "0001-x.md").write_text("plan\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "prereg")
    (src / "artifacts").mkdir()
    (src / "artifacts" / "a.json").write_text("{}\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "artifact")
    ship_check.check_prereg_link(_ctx(src), "prereg/0001-x.md", "artifacts/a.json")
    with pytest.raises(ship_check.GateError, match="does not predate"):
        ship_check.check_prereg_link(_ctx(src), "artifacts/a.json", "prereg/0001-x.md")
    # In a shallow clone both files seem to start at the cut; the gate says why it cannot tell.
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{src}", str(shallow))
    with pytest.raises(ship_check.GateError, match="shallow clone"):
        ship_check.check_prereg_link(_ctx(shallow), "prereg/0001-x.md", "artifacts/a.json")


def test_utc_time() -> None:
    a = ship_check.utc_time("2026-11-05T00:00:00Z")
    b = ship_check.utc_time("2026-11-05T01:00:00+01:00")
    c = ship_check.utc_time("2026-11-05T00:00:01")
    assert a == b and c > a


def _g7_repo(
    root: Path, rows: list[dict[str, Any]], post_datasets: int = 200, post_code: str = ""
) -> None:
    """A git repo with a frozen E1 preregistration, then E1 artifacts built from ``rows``."""
    import hashlib
    import json
    import subprocess

    def git(*args: str) -> None:
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "PATH": "/usr/bin:/bin",
        }
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env)

    design = {
        "factors": {f: ["0", "1"] for f in ("harness", "timeout", "steps", "temperature")},
        "models": [
            {"id": "m1", "family": "a", "backend": "local"},
            {"id": "m2", "family": "b", "backend": "local"},
            {"id": "c1", "family": "claude", "backend": "claude"},
        ],
    }
    (root / "prereg").mkdir(parents=True)
    prereg = root / "prereg" / "0004-e1.md"
    prereg.write_text("# E1\n\n```json e1-design\n" + json.dumps(design) + "\n```\n")
    sha = hashlib.sha256(prereg.read_bytes()).hexdigest()
    entry = {"file": "prereg/0004-e1.md", "sha256": sha, "frozen_at": "2026-11-05T00:00:00Z"}
    (root / "prereg" / "CHAIN.jsonl").write_text(json.dumps(entry) + "\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "freeze")
    e1 = root / "artifacts" / "e1"
    e1.mkdir(parents=True)
    for row in rows:
        row.update(prereg="prereg/0004-e1.md", prereg_sha256=sha)
    (e1 / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    interval = {"estimate": 0.1, "lo": 0.05, "hi": 0.2, "share": 0.1, "share_lo": 0.0}
    code = {"hash": "c" * 16, "validated_by": {}, "amendment": None}
    vc = {"components": [{**interval, "name": "task", "share_hi": 0.3}], "analysis_code": code}
    (e1 / "variance_components.json").write_text(json.dumps(vc))
    post = {
        "prereg": "prereg/0004-e1.md",
        "prereg_sha256": sha,
        "synthetic": True,
        "analysis_code": post_code or code["hash"],
        "components": {"task": {"datasets": 200}, "harness": {"datasets": post_datasets}},
        "not_validated": [],
    }
    (e1 / "post_check.json").write_text(json.dumps(post))
    (e1 / "mde.json").write_text(json.dumps({"rows": [{"mde": 0.1, "lo": 0.05, "hi": 0.2}]}))
    files = {
        f"artifacts/e1/{n}": hashlib.sha256((e1 / n).read_bytes()).hexdigest()
        for n in ("runs.jsonl", "variance_components.json", "mde.json")
    }
    manifest = {"prereg": "prereg/0004-e1.md", "files": files}
    (e1 / "manifest.json").write_text(json.dumps(manifest))
    git("add", "-A")
    git("commit", "-q", "-m", "bank")


def _g7_rows(local: int, claude: int, status: str = "ok") -> list[dict[str, Any]]:
    rows = []
    for i in range(local + claude):
        model = ("m1", "m2")[i % 2] if i < local else "c1"
        rows.append(
            {
                "run_id": f"r{i}",
                "confirmatory": True,
                "started_at": "2026-11-06T01:00:00+00:00",
                "model_id": model,
                "factors": {"harness": "0", "timeout": "1"},
                "outcome": i % 2,
                "status": status,
                "day": f"2026-11-0{6 + i % 3}",
            }
        )
    return rows


def test_g7_counts_runs_that_ran_and_rejects_duplicates(tmp_path: Path) -> None:
    ok = tmp_path / "ok"
    _g7_repo(ok, _g7_rows(900, 160))
    assert ship_check.g7(_ctx(ok)).startswith("1060 runs (160 Claude), 3 models, 3 days")
    # Padding with infra_error rows (runs that did not run the task) cannot pass the floors.
    padded = tmp_path / "padded"
    rows = _g7_rows(800, 160) + [
        {**r, "run_id": f"x{i}"} for i, r in enumerate(_g7_rows(200, 0, "infra_error"))
    ]
    _g7_repo(padded, rows)
    with pytest.raises(ship_check.GateError, match="960 confirmatory task runs < 1000"):
        ship_check.g7(_ctx(padded))
    claude_short = tmp_path / "claude"
    rows = _g7_rows(1000, 140) + [
        {**r, "run_id": f"y{i}"} for i, r in enumerate(_g7_rows(0, 20, "infra_error"))
    ]
    _g7_repo(claude_short, rows)
    with pytest.raises(ship_check.GateError, match="140 Claude-tier runs < 150"):
        ship_check.g7(_ctx(claude_short))
    dup = tmp_path / "dup"
    rows = _g7_rows(900, 160)
    _g7_repo(dup, [*rows, dict(rows[0])])
    with pytest.raises(ship_check.GateError, match="banked more than once"):
        ship_check.g7(_ctx(dup))
    # The post-E1 check must have run on all its datasets, under the tables' analysis code.
    short = tmp_path / "post-short"
    _g7_repo(short, _g7_rows(900, 160), post_datasets=150)
    with pytest.raises(ship_check.GateError, match="lacks 200 datasets"):
        ship_check.g7(_ctx(short))
    other = tmp_path / "post-code"
    _g7_repo(other, _g7_rows(900, 160), post_code="d" * 16)
    with pytest.raises(ship_check.GateError, match="ran other analysis code"):
        ship_check.g7(_ctx(other))
    missing = tmp_path / "post-missing"
    _g7_repo(missing, _g7_rows(900, 160))
    (missing / "artifacts" / "e1" / "post_check.json").unlink()
    with pytest.raises(ship_check.GateError):
        ship_check.g7(_ctx(missing))


def test_budget_counts_both_ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    runs = [{"ts": "2026-11-05T01:00:00+00:00", "kind": "agent_run", "turns": 8}] * 4
    a, b = tmp_path / "ledger.jsonl", tmp_path / "ledger-claude.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in runs))
    monkeypatch.setattr(budget, "LEDGERS", (a, b))
    monkeypatch.delenv("CAP_SHARE", raising=False)
    assert budget.main() == 0  # 4 agent runs, cap 6 at cap share 0.2
    b.write_text("".join(json.dumps(r) + "\n" for r in runs))
    assert budget.main() == 1  # 8 on one day across the two ledgers


def _g6_repo(
    root: Path,
    components: list[str],
    *,
    rows_ok: bool = True,
    code: str | None = "a" * 16,
    raw: str = "match",
    task_var: float | None = None,
) -> Path:
    import hashlib
    import json
    import subprocess

    def git(*args: str) -> None:
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "PATH": "/usr/bin:/bin",
        }
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env)

    config: dict[str, object] = {"design": {"n_tasks": 30}, "settings": {"level": 0.95}}
    if task_var is not None:
        config["planted"] = {"task_var": task_var}
    seeds = list(range(200))
    (root / "prereg").mkdir(parents=True)
    text = "# G6\n\n"
    for name, value in (
        ("recovery-config", config),
        ("g6-seeds", seeds),
        ("g6-components", ["task", "harness"]),
    ):
        text += f"```json {name}\n{json.dumps(value)}\n```\n\n"
    (root / "prereg" / "0006-g6.md").write_text(text)
    chain = {"file": "prereg/0006-g6.md", "frozen_at": "2026-11-11T04:21:42Z"}
    (root / "prereg" / "CHAIN.jsonl").write_text(json.dumps(chain) + "\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "freeze")

    def comp(i: int) -> dict[str, float]:
        hit = rows_ok or i % 4  # a quarter of misses when not ok
        return {"planted": 1.0, "estimate": 1.0, "lo": 0.5, "hi": 1.5 if hit else 0.9}

    datasets = [
        {"seed": s, "components": {c: comp(s) for c in components}, "error": None} for s in seeds
    ]
    bias = {c: 0.0 for c in components}
    artifact = {
        "prereg": "prereg/0006-g6.md",
        "nominal": 0.95,
        "config": config,
        "environment": {"env": hashlib.sha256(b"e").hexdigest()[:16]},
        "analysis_code": code,
        "datasets": datasets,
        "bias": bias,
        "failed_fits": sum(1 for d in datasets if d["error"]),  # as noisefloor.recovery banks it
    }
    (root / "artifacts" / "g6").mkdir(parents=True)
    (root / "artifacts" / "g6" / "recovery.json").write_text(json.dumps(artifact))
    stamp = {
        "env": artifact["environment"]["env"],
        "analysis": code,
        "src_dirty": raw == "dirty",
        "at": "2026-11-10T00:00:00+00:00" if raw == "early" else "2026-11-12T00:00:00+00:00",
    }
    rows = [{"seed": d["seed"], "components": d["components"], "stamp": stamp} for d in datasets]
    if raw == "differ":
        rows[3] = {**rows[3], "components": {c: {**comp(3), "estimate": 9.0} for c in components}}
    if raw == "short":
        rows = rows[:-1]
    if raw != "missing":
        lines = "".join(json.dumps(r) + "\n" for r in rows)
        (root / "artifacts" / "g6" / "raw.jsonl").write_text(lines)
    git("add", "-A")
    git("commit", "-q", "-m", "bank")
    return root


def test_g6_recounts_failed_fits(tmp_path: Path) -> None:
    import json

    root = _g6_repo(tmp_path / "r", ["task", "harness"])
    path = root / "artifacts" / "g6" / "recovery.json"
    data = json.loads(path.read_text())
    for stated in (7, "0", None):
        path.write_text(json.dumps({**data, "failed_fits": stated}))
        with pytest.raises(ship_check.GateError, match="failed_fits"):
            ship_check.g6(_ctx(root))


def test_g6_checks_components_config_and_coverage(tmp_path: Path) -> None:
    good = _g6_repo(tmp_path / "good", ["task", "harness"])
    assert ship_check.g6(_ctx(good)).startswith("200 datasets (0 failed fits)")
    extra = _g6_repo(tmp_path / "extra", ["task", "harness", "score:m0"])
    with pytest.raises(ship_check.GateError, match="g6-components"):
        ship_check.g6(_ctx(extra))
    short = _g6_repo(tmp_path / "short", ["task"])
    with pytest.raises(ship_check.GateError, match="g6-components"):
        ship_check.g6(_ctx(short))
    low = _g6_repo(tmp_path / "low", ["task", "harness"], rows_ok=False)
    with pytest.raises(ship_check.GateError, match="coverage"):
        ship_check.g6(_ctx(low))
    blank = _g6_repo(tmp_path / "blank", ["task", "harness"], code=None)
    with pytest.raises(ship_check.GateError, match="analysis_code"):
        ship_check.g6(_ctx(blank))
    # The artifact must be its committed raw rows, from one environment and a clean src/.
    for kind, message in (
        ("missing", "missing artifacts/g6/raw.jsonl"),
        ("differ", "differs from its raw row"),
        ("short", "exactly the prereg's seeds"),
        ("dirty", "dirty src"),
        ("early", "before prereg/0006-g6.md was frozen"),
    ):
        bad = _g6_repo(tmp_path / f"raw-{kind}", ["task", "harness"], raw=kind)
        with pytest.raises(ship_check.GateError, match=message):
            ship_check.g6(_ctx(bad))
    # Planted values the recovery-config fixes are the ones the datasets were scored on.
    fixed = _g6_repo(tmp_path / "fixed", ["task", "harness"], task_var=1.0)
    assert ship_check.g6(_ctx(fixed)).startswith("200 datasets")
    wrong = _g6_repo(tmp_path / "wrong", ["task", "harness"], task_var=2.0)
    with pytest.raises(ship_check.GateError, match="planted value"):
        ship_check.g6(_ctx(wrong))
    # E0 part 2, once banked, must have run the same analysis code.
    e0 = good / "artifacts" / "e0"
    e0.mkdir(parents=True)
    (e0 / "coverage-0005.json").write_text('{"analysis_code": "b' + "b" * 15 + '"}')
    with pytest.raises(ship_check.GateError, match="E0 part 2"):
        ship_check.g6(_ctx(good))
    (e0 / "coverage-0005.json").write_text('{"analysis_code": "' + "a" * 16 + '"}')
    assert ship_check.g6(_ctx(good)).startswith("200 datasets")


def test_retired_headline_cells_count_only_before_e1_data(tmp_path: Path) -> None:
    import json

    pre = tmp_path / "prereg"
    pre.mkdir()
    (pre / "0003-grid.md").write_text(
        "# 0003\n\nHeadline cells (E2): `S-a`. Every headline cell must\npass.\n\n"
        '```json e0-grid\n[{"cell": "S-a"}]\n```\n'
    )
    config = '```json recovery-config\n{"settings": {"share_interval": "%s"}}\n```\n\n'
    (pre / "0005-more.md").write_text(
        "---\namends: 0003\n---\n# 0005\n\n"
        '```json e0-grid\n[{"cell": "G-c"}, {"cell": "G-d"}, {"cell": "L-a", "method": "m",'
        ' "interval_type": "cluster_t"}]\n```\n\n'
        '```json headline\n{"e1 c": "G-c", "e1 d": "G-d", "e1 l": "L-a"}\n```\n\n'
        '```json headline-kinds\n{"G-c": "share", "G-d": "mde", "L-a": "local-score"}\n```\n\n'
        + config
        % "plugin"
    )
    swap = (
        "---\namends: 0003\n---\n# 0007\n\n"
        '```json e0-grid\n[{"cell": "G-e"}]\n```\n\n'
        '```json headline\n{"e1 c": "G-e"}\n```\n\n'
        '```json headline-kinds\n{"G-e": "%s"}\n```\n\n'
        '```json retired-headline\n["G-c"]\n```\n\n'
    )
    (pre / "0007-swap.md").write_text(swap % "share" + config % "percentile")
    allows = '```json analysis-code\n{"allows": "' + "e" * 16 + '"}\n```\n'
    (pre / "0008-e1.md").write_text("---\namends: 0004\n---\n# allows the new code\n\n" + allows)
    chain = [
        {"file": "prereg/0003-grid.md", "frozen_at": "2026-11-01T00:00:00Z"},
        {"file": "prereg/0005-more.md", "frozen_at": "2026-11-02T00:00:00Z"},
        {"file": "prereg/0007-swap.md", "frozen_at": "2026-11-03T00:00:00Z"},
        {"file": "prereg/0008-e1.md", "frozen_at": "2026-11-06T00:00:00Z"},
    ]
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
    ctx = _ctx(tmp_path)
    grids = ship_check.e0_grids(ctx)
    assert ship_check.frozen_headline_cells(ctx, grids) == {"S-a", "G-d", "G-e", "L-a"}
    (pre / "0007-swap.md").write_text(swap % "mde" + config % "percentile")  # no share cell
    with pytest.raises(ship_check.GateError, match="retires share cells with no replacement"):
        ship_check.frozen_headline_cells(ctx, grids)
    # The same method on new seeds is no replacement (review final-stats-4).
    (pre / "0007-swap.md").write_text(swap % "share" + config % "plugin")
    with pytest.raises(ship_check.GateError, match="test the same method"):
        ship_check.frozen_headline_cells(ctx, grids)
    (pre / "0007-swap.md").write_text(swap % "share")  # no recovery-config of its own
    with pytest.raises(ship_check.GateError, match="test the same method"):
        ship_check.frozen_headline_cells(ctx, grids)
    # A replaced non-GLMM kind needs new cells with another method or interval type.
    local = (
        "---\namends: 0003\n---\n# 0007\n\n"
        '```json e0-grid\n[{"cell": "L-b", "method": "m", "interval_type": "%s"}]\n```\n\n'
        '```json headline\n{"e1 l": "L-b"}\n```\n\n'
        '```json headline-kinds\n{"L-b": "local-score"}\n```\n\n'
        '```json retired-headline\n["L-a"]\n```\n'
    )
    (pre / "0007-swap.md").write_text(local % "cluster_t")
    with pytest.raises(ship_check.GateError, match="test the same method"):
        ship_check.frozen_headline_cells(ctx, grids)
    (pre / "0007-swap.md").write_text(local % "cluster_bootstrap")
    assert "L-b" in ship_check.frozen_headline_cells(ctx, grids)
    # Without an amendment of the E1 preregistration, nothing allows the new method.
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain[:3]))
    with pytest.raises(ship_check.GateError, match="no amendment of prereg 0004"):
        ship_check.frozen_headline_cells(ctx, grids)
    # An amendment of 0004 for another purpose (a rebuilt server) allows no new method.
    server = '```json llama-server\n{"sha256": "' + "f" * 64 + '"}\n```\n'
    (pre / "0008-e1.md").write_text("---\namends: 0004\n---\n# rebuilt server\n\n" + server)
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
    with pytest.raises(ship_check.GateError, match="no amendment of prereg 0004"):
        ship_check.frozen_headline_cells(ctx, grids)
    (pre / "0008-e1.md").write_text("---\namends: 0004\n---\n# allows the new code\n\n" + allows)
    # Under the task jackknife the box rule has no effect: changing it alone is no new method.
    jack = {"fixed_interval": "jackknife"}
    assert ship_check.glmm_rule("fixed", {**jack, "box_interval": "basic"}) == (
        ship_check.glmm_rule("fixed", {**jack, "box_interval": "percentile"})
    )
    box = {"fixed_interval": "box", "box_interval": "basic"}
    assert ship_check.glmm_rule("fixed", box) != ship_check.glmm_rule("fixed", jack)
    assert ship_check.glmm_rule("fixed", box) != (
        ship_check.glmm_rule("fixed", {**box, "box_interval": "student"})
    )
    (pre / "0007-swap.md").write_text(swap % "share" + config % "percentile")
    e1 = tmp_path / "artifacts" / "e1"
    e1.mkdir(parents=True)
    run = {"confirmatory": True, "started_at": "2026-11-05T00:01:00+00:00"}
    (e1 / "runs.jsonl").write_text(json.dumps(run) + "\n")
    with pytest.raises(ship_check.GateError, match="no amendment of prereg 0004"):
        ship_check.frozen_headline_cells(ctx, grids)  # 0008 was frozen after E1 data
    late = [*chain[:2], {**chain[2], "frozen_at": "2026-11-06T00:00:00Z"}, chain[3]]
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps(e) + "\n" for e in late))
    with pytest.raises(ship_check.GateError, match="after E1 data exist"):
        ship_check.frozen_headline_cells(ctx, grids)


def test_ship_check_and_generator_map_cells_to_the_same_functions() -> None:
    from noisefloor import e0_validity

    assert ship_check.FUNCTION_OF == e0_validity.FUNCTIONS
    assert {"glmm_task_jackknife", "glmm_plugin_share"} <= ship_check.RESAMPLING_TYPES


def test_noise_floor_artifact_is_current_and_follows_its_formula() -> None:
    import math

    from scipy import stats

    noise_floor = load("noise_floor")
    assert noise_floor.main(["--check"]) == 0  # the banked artifact equals a fresh build
    pair = {"higher": "a", "lower": "b", "n_tasks": 51, "difference": 0.02}
    t = float(stats.t.ppf(0.975, 50))
    pair.update(lo=0.02 - 0.1 * t, hi=0.02 + 0.1 * t)  # standard error 0.1
    floor = noise_floor.board_floor({"sets": {"primary": {"level": 0.95, "q1": {"pairs": [pair]}}}})
    z = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.8))
    assert math.isclose(floor["median_mde"], z * 0.1, rel_tol=1e-9)
    assert floor["n_gap_at_least_mde"] == 0 and floor["median_abs_gap"] == 0.02


def test_first_screen_interval_reads_the_rendered_text() -> None:
    marked = "differ by (95% CI [<!-- claim:a -->-0.041, <!-- claim:b -->+0.077])"
    assert ship_check.first_screen_interval(marked)
    assert ship_check.first_screen_interval("gap 0.02 (CI [0.01, 0.03])")
    assert not ship_check.first_screen_interval("gap 0.02, CI from 0.01 to 0.03")
    assert not ship_check.first_screen_interval("range [0.01, 0.03] with no interval named")


def test_g12_matches_whole_review_ids() -> None:
    log = "# Review log\n\n- N10: something\n  * **N2.** another\n\nN3 and G13 are mentioned.\n"
    assert ship_check.id_listed("N10", log) and ship_check.id_listed("N2", log)
    assert not ship_check.id_listed("N1", log)  # N10 does not list N1
    assert not ship_check.id_listed("", log)
    assert not ship_check.id_listed("N3", log)  # a mention is not an entry (D-069)
    review = load("review")
    for text in (log, log.replace("- N10", "- 2026-11-12 N10")):
        for issue_id in ("N10", "N2", "N1", "N3"):
            assert review.id_listed(issue_id, text) == ship_check.id_listed(issue_id, text)
    hidden = (
        "# Review log\n\nThe format:\n\n```\n- N99: not an entry\n```\n",
        "# Review log\n\n~~~text\n- N99: not an entry\n~~~\n",
        "# Review log\n\n<!--\n- N99: hidden, not rendered\n-->\n",
        "# Review log\n\nThe format is:\n\n    - N99: shown as code\n",
        # D-071: text after a comment on its line is part of an HTML block, not a list item.
        "# Review log\n\n<!-- note -->- N99: after a comment\n",
        "# Review log\n\n<!--\nhidden\n-->- N99: after a comment\n",
        "# Review log\n\n<!-- TODO: tidy\n\n- N99: after an unclosed comment\n",
        "- <!-- note\n  - N99: inside a comment that opens an item\n  -->\n",
    )
    for text in hidden:  # D-069: what renders no list item is not an entry
        assert not ship_check.id_listed("N99", text) and not review.id_listed("N99", text), text
    assert ship_check.id_listed("N99", "+ N99: a list item\n")
    listed = (
        "- N99: an item <!-- note -->\n",
        "<!-- note -->\n- N99: after a comment line\n",
        "- <!-- status: open --> N99: an item\n",
    )
    for text in listed:
        assert ship_check.id_listed("N99", text) and review.id_listed("N99", text), text
    assert review.id_listed("N99", "```\ncode\n```\n\n- N99: after the block\n")
    ids = ("B7", "N12", "REPRO-4", "SEC-11", "STATS-2", "HYG-17", "NEXT-1")
    not_ids = ("G13", "E1", "TB2", "D-068", "P3", "N", "N12a", "n12", "REPRO4", "X-1")
    for pattern in (ship_check.ISSUE_ID, review.ISSUE_ID):
        assert all(pattern.fullmatch(i) for i in ids)
        assert not any(pattern.fullmatch(i) for i in not_ids)


def test_e0_glmm_seed_matches_the_study_code() -> None:
    from noisefloor.recovery import e0_glmm_seed

    for group in ("e1", "e1-het", "e1-local-eq"):
        for i in (0, 1, 499, 1999):
            assert ship_check.e0_glmm_seed(group, i) == e0_glmm_seed(group, i)


def test_raw_covered_ties_lines_to_seeds_and_stamps(tmp_path: Path) -> None:
    import json

    raw = tmp_path / "artifacts" / "e0" / "raw"
    raw.mkdir(parents=True)
    stamp = {"env": "e" * 16, "analysis": "a" * 16, "src_dirty": False}

    def write(rows: list[dict[str, object]]) -> None:
        (raw / "G-x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def line(i: int, **extra: object) -> dict[str, object]:
        seed = ship_check.e0_glmm_seed("g", i)
        return {
            "i": i,
            "seed": seed,
            "lo": 0.0,
            "hi": 1.0,
            "truth": 0.5,
            "hit": None,
            "stamp": stamp,
            **extra,
        }

    ctx = _ctx(tmp_path)
    kw = {"group": "g", "env": "e" * 16, "code": "a" * 16}
    write([line(i) for i in range(4)])
    assert ship_check.raw_covered(ctx, "G-x", 4, **kw) == 4
    write([line(0), line(1, seed=7), line(2), line(3)])
    with pytest.raises(ship_check.GateError, match="seed"):
        ship_check.raw_covered(ctx, "G-x", 4, **kw)
    write([line(0), line(1), line(2, stamp={**stamp, "analysis": "b" * 16}), line(3)])
    with pytest.raises(ship_check.GateError, match="analysis code"):
        ship_check.raw_covered(ctx, "G-x", 4, **kw)
    write([line(0), line(1), line(2), line(3, stamp={**stamp, "src_dirty": True})])
    with pytest.raises(ship_check.GateError, match="dirty"):
        ship_check.raw_covered(ctx, "G-x", 4, **kw)
    # A later line for an index replaces an earlier one (prereg 0005) in the count, but every
    # line is checked, as the bank checks every line it reads.
    write([line(0, hit=False), line(0), line(1), line(2), line(3)])
    assert ship_check.raw_covered(ctx, "G-x", 4, **kw) == 4
    write([line(0, stamp={**stamp, "env": "x"}), line(0), line(1), line(2), line(3)])
    with pytest.raises(ship_check.GateError, match="another environment"):
        ship_check.raw_covered(ctx, "G-x", 4, **kw)


PREREG_0005 = "prereg/0005-e0-glmm-cells.md"


def test_g6_planted_truths_add_half_of_each_task_by_factor_variance() -> None:
    """The task truth is the study's (G6 verifier), and every truth named matches the study.

    Each value equals ``noisefloor.recovery``'s planted value on a dataset simulated from
    prereg 0005's recovery-config, with and without group e1-het's task-by-factor variances.
    """
    import math

    from noisefloor import recovery

    het = {"harness": 0.25, "steps": 0.25, "timeout": 0.25}
    planted = {
        "task_var": 4.0,
        "model_task_var": 0.5,
        "model": [0.6, 0.0, -0.6],
        "factors": {"harness": 0.5, "concurrency": 0.0},
        "interactions": het,
    }
    assert ship_check.g6_planted_truths({"planted": planted}) == pytest.approx(
        {
            "task": 4.0 + 0.75 / 2,
            "model:task": 0.5,
            "model": 0.24,
            "harness": 0.5**2 / 4,
            "concurrency": 0.0,
            "share:concurrency": 0.0,
        }
    )
    assert ship_check.g6_planted_truths({"planted": {"task_var": 4.0}}) == {"task": 4.0}
    config = ship_check.prereg_block(_ctx(TOOLS.parent), PREREG_0005, "recovery-config")
    analyzed = ["task", "model:task", *recovery.FIXED_TERMS]
    for inter in ({}, het):
        block = {**config, "planted": {**config["planted"], "interactions": inter}}
        design, plants, _ = recovery.config_from(block)
        values = recovery.planted_values(design, plants, recovery.simulate(design, plants, 11))
        values.update(recovery.planted_shares(values, analyzed))
        truths = ship_check.g6_planted_truths(block)
        named = {"task", "model:task", "model", *recovery.TWO_LEVEL, "share:concurrency"}
        assert set(truths) == named
        for name, value in truths.items():
            assert math.isclose(values[name], value, abs_tol=1e-12), name


def test_raw_covered_checks_the_truth_a_config_fixes(tmp_path: Path) -> None:
    """Review N22: with ``truth``, every counted line must carry that planted value."""
    import json

    raw = tmp_path / "artifacts" / "e0" / "raw"
    raw.mkdir(parents=True)

    def write(truths: list[float | None]) -> None:
        rows = [
            {"i": i, "seed": ship_check.e0_glmm_seed("g", i), "lo": 0.0, "hi": 1.0, "truth": t}
            for i, t in enumerate(truths)
        ]
        (raw / "G-x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    ctx = _ctx(tmp_path)
    write([0.04000000000000001, 0.04, 0.04])  # the study's float, within 1e-12 of 0.04
    assert ship_check.raw_covered(ctx, "G-x", 3, group="g", truth=0.04) == 3
    write([0.04, 0.05, 0.04])
    with pytest.raises(ship_check.GateError, match=r"cell G-x: replicate 1 .*planted.* 0\.04 "):
        ship_check.raw_covered(ctx, "G-x", 3, group="g", truth=0.04)
    assert ship_check.raw_covered(ctx, "G-x", 3, group="g") == 3  # no fixed truth: unchecked
    write([0.04, 0.04, None])
    with pytest.raises(ship_check.GateError, match="replicate 2"):
        ship_check.raw_covered(ctx, "G-x", 3, group="g", truth=0.04)
    write([0.04, 0.04, 0.9])  # a line past the counted replicates is not checked
    assert ship_check.raw_covered(ctx, "G-x", 2, group="g", truth=0.04) == 2


def test_grouped_truths_apply_a_cells_overrides_to_top_level_planted_keys(tmp_path: Path) -> None:
    """A group's planted values are the recovery-config's with the cell's overrides replacing
    whole top-level keys, as noisefloor.recovery.run_e0_glmm builds them (review N22)."""
    import json

    planted = {
        "model": [0.6, 0.0, -0.6],
        "factors": {"harness": 0.5, "concurrency": 0.0},
        "day": [0.0, 0.1],
        "task_var": 4.0,
        "model_task_var": 0.5,
        "interactions": {},
    }
    (tmp_path / "prereg").mkdir()
    config = "```json recovery-config\n" + json.dumps({"planted": planted}) + "\n```\n"
    (tmp_path / "prereg" / "0005-x.md").write_text(config)

    def cell(cid: str, group: str | None, component: str, **over: object) -> dict[str, object]:
        params: dict[str, object] = {"component": component}
        if group is not None:
            params["group"] = group
        if over:
            params["planted"] = over
        return {"cell": cid, "params": params}

    eq = [0.3, 0.3, -0.3]
    cells = [
        cell("G-a-task", "a", "task"),
        cell("H-a-concurrency", "a", "share:concurrency"),
        cell("G-a-day", "a", "day"),  # set by each dataset's batches: not fixed
        cell("G-b-task", "b", "task", interactions={"harness": 0.25, "steps": 0.25}),
        cell("G-c-model", "c", "model", model=eq),
        cell("G-c-harness", "c", "harness", model=eq),
        cell("G-d-harness", "d", "harness", factors={"harness": 0.2}),
        cell("H-d-concurrency", "d", "share:concurrency", factors={"harness": 0.2}),
        cell("L-e-score", "e", "score:m0"),
        cell("S-f", None, "task"),  # not a grouped cell
    ]
    truths = ship_check.grouped_truths(_ctx(tmp_path), "prereg/0005-x.md", cells)
    assert truths == pytest.approx(
        {
            "G-a-task": 4.0,
            "H-a-concurrency": 0.0,
            "G-b-task": 4.25,
            "G-c-model": 0.08,
            "G-c-harness": 0.0625,
            "G-d-harness": 0.01,  # the override replaced factors, concurrency with it
        }
    )
    # A grid without grouped cells needs no recovery-config (the base grid has none).
    assert ship_check.grouped_truths(_ctx(tmp_path), "prereg/none.md", cells[-1:]) == {}


def test_g5_hands_each_grouped_cell_its_fixed_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G5 passes raw_covered the truth a grouped cell's config fixes, and None otherwise (N22)."""
    import json

    def entry(cid: str, kind: str, reps: int, **params: str) -> dict[str, object]:
        cell: dict[str, object] = {"cell": cid, "method": "m", "interval_type": kind}
        cell.update(nominal=0.95, replicates=reps)
        return {**cell, "params": params} if params else cell

    base = [entry("S-a", "t", 2000)]
    glmm = [
        entry("G-e1-task", "parametric_bootstrap", 500, group="e1", component="task"),
        entry("G-e1-day", "parametric_bootstrap", 500, group="e1", component="day"),
    ]
    config = {"planted": {"task_var": 4.0, "interactions": {"harness": 0.5}}}
    pre = tmp_path / "prereg"
    pre.mkdir()
    (pre / "0003-grid.md").write_text("```json e0-grid\n" + json.dumps(base) + "\n```\n")
    (pre / "0005-glmm.md").write_text(
        "---\namends: 0003\n---\n```json e0-grid\n" + json.dumps(glmm) + "\n```\n\n"
        "```json recovery-config\n" + json.dumps(config) + "\n```\n"
    )
    chain = [
        {"file": f"prereg/{name}", "frozen_at": "2026-11-11T00:00:00Z"}
        for name in ("0003-grid.md", "0005-glmm.md")
    ]
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
    e0 = tmp_path / "artifacts" / "e0"
    e0.mkdir(parents=True)
    stamps = {"environment": {"env": "e" * 16}, "analysis_code": "a" * 16}
    for art, prereg, cells in (
        ("coverage.json", "prereg/0003-grid.md", base),
        ("coverage-0005.json", "prereg/0005-glmm.md", glmm),
    ):
        # Every replicate covered: coverage 1 and MCSE 0, as floats, as the bank writes them.
        banked = [{**c, "covered": c["replicates"], "coverage": 1.0, "mcse": 0.0} for c in cells]
        extra = stamps if art != "coverage.json" else {}
        (e0 / art).write_text(json.dumps({"prereg": prereg, "cells": banked, **extra}))
    seen: dict[str, object] = {}

    def recount(ctx: object, cell: str, reps: int, **kw: object) -> int:
        seen[cell] = kw.get("truth")
        return reps

    monkeypatch.setattr(ship_check, "check_prereg_link", lambda *args: None)
    monkeypatch.setattr(ship_check, "raw_covered", recount)
    with pytest.raises(ship_check.GateError, match="names no headline cells"):  # after the cells
        ship_check.g5(_ctx(tmp_path))
    assert seen == {"S-a": None, "G-e1-task": 4.25, "G-e1-day": None}


def test_e1_raw_lines_carry_the_planted_values_0005_fixes() -> None:
    """Review N22 on the real rows: a grouped cell's lines carry the truth prereg 0005 fixes.

    The checked cells are pinned for every group (the local-arm groups have none). Only each
    line's ``truth`` is read, never an estimate or an interval; a cell whose raw file the running
    study has not started yet is skipped, and a final line not yet finished (no newline) is left
    out.
    """
    import json

    repo = TOOLS.parent
    ctx = _ctx(repo)
    grid = ship_check.prereg_block(ctx, PREREG_0005, "e0-grid")
    grouped = [c for c in grid if (c.get("params") or {}).get("group")]
    fixed = ship_check.grouped_truths(ctx, PREREG_0005, grouped)
    names = ("task", "model_task", "model", "harness", "timeout", "steps", "temperature")
    het = ("model", "harness", "timeout", "steps", "temperature")
    assert sorted(fixed) == sorted(
        [
            *(f"G-e1-{n}" for n in names),
            "G-e1-concurrency",
            "H-e1-concurrency",
            *(f"G-het-{n}" for n in het),
            "G-het-concurrency",
            "H-het-concurrency",
        ]
    )
    checked = 0
    for cid, value in sorted(fixed.items()):
        path = repo / "artifacts" / "e0" / "raw" / f"{cid}.jsonl"
        if not path.exists():
            continue
        *complete, _ = path.read_text().split("\n")
        for number, line in enumerate(complete, 1):
            if line.strip():
                truth = json.loads(line)["truth"]
                assert truth is not None and abs(truth - value) <= 1e-12, (
                    f"{cid} line {number}: truth {truth}, planted {value}"
                )
                checked += 1
    if checked == 0:
        pytest.skip("no raw lines yet for any grouped cell with a fixed truth")


def test_junit_skips_flag_r_backed_tests(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuites><testsuite tests="3">'
        '<testcase classname="tests.test_recovery" name="test_a">'
        '<skipped message="R, lme4, or rpy2 not available"/></testcase>'
        '<testcase classname="tests.test_x" name="test_b"><skipped message="no docker"/></testcase>'
        '<testcase classname="tests.test_x" name="test_c"/></testsuite></testsuites>'
    )
    skips = ship_check.junit_skips(report)
    assert len(skips) == 2
    flagged = [n for n, why in skips if ship_check.R_SKIP_RE.search(why)]
    assert flagged == ["tests.test_recovery::test_a"]


def test_derived_artifacts_named_in_claims_have_checks() -> None:
    import json

    claims = json.loads((TOOLS.parent / "artifacts" / "claims.json").read_text())["claims"]
    cited = {c["artifact"] for c in claims}
    covered = {path for check in ship_check.DERIVED_CHECKS for path in check.covers}
    for derived in ("artifacts/e2/noise_floor.json", "artifacts/method_pilots/summary.json"):
        assert derived not in cited or derived in covered
    # The two validation summaries and their tables are rebuilt by one command, which names the
    # files it compared (G10 accounts for each cited artifact; tests/test_claim_sources.py).
    commands = {check.name: check for check in ship_check.DERIVED_CHECKS}
    summaries = commands["validation summaries"]
    assert summaries.cmd == ("python", "tools/validity_summary.py", "--check")
    for derived in ("artifacts/e0/summary-0005.json", "artifacts/g6/summary.json"):
        assert derived in summaries.covers


def test_no_em_dash_in_any_authored_file() -> None:
    """Rule 12 (no em dashes anywhere) over every tracked file we write.

    Banked data (artifacts/) and recorded third-party fixtures keep their bytes as banked.
    """
    import subprocess

    repo = TOOLS.parent
    files = subprocess.run(
        ["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True
    ).stdout.split(b"\0")
    em = "\u2014".encode()
    hits = []
    for name in (f.decode() for f in files if f):
        if name.startswith(("artifacts/", "tests/fixtures/")):
            continue
        path = repo / name
        if path.is_file() and em in path.read_bytes():
            hits.append(name)
    assert hits == []


def test_review_drift_shows_a_moved_files_old_path(tmp_path: Path) -> None:
    """B3: a file moved into artifacts/review/ must not hide that it left the reviewed code."""
    import subprocess

    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "PATH": "/usr/bin:/bin",
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True, env=env
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "rank.py").write_text("x = 1\n" * 50)
    git("add", "-A")
    git("commit", "-q", "-m", "reviewed")
    reviewed = git("rev-parse", "HEAD")
    (tmp_path / "artifacts" / "review").mkdir(parents=True)
    git("mv", "src/rank.py", "artifacts/review/rank.py")
    git("commit", "-q", "-m", "move")
    head = git("rev-parse", "HEAD")
    changed = ship_check.review_drift(tmp_path, reviewed, head)
    assert "src/rank.py" in changed and "artifacts/review/rank.py" in changed
    review = load("review")
    review.REPO = tmp_path
    assert "src/rank.py" in review.drift(reviewed, head)


CI_YML = (TOOLS.parent / ".github" / "workflows" / "ci.yml").read_text()
RUN_CI = "        run: make ci\n"


def _ci(*edits: tuple[str, str]) -> list[str]:
    """ci_workflow_problems for the real ci.yml after the given (old, new) replacements."""
    text = CI_YML
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    return list(ship_check.ci_workflow_problems(text))


def test_g3_passes_the_real_ci_yml_and_its_plain_variants() -> None:
    assert _ci() == []
    block = 'python-version:\n          - "3.11"\n          - "3.12"\n'
    assert _ci(('python-version: ["3.11", "3.12"]\n', block)) == []
    assert _ci((RUN_CI, '        run: "make ci"\n')) == []
    assert ship_check._yaml_code('run: echo "a # b"  # note') == 'run: echo "a # b"'


def test_g3_counts_nothing_a_comment_says() -> None:
    """B10: a commented-out `run: make ci` and a version named only in a comment do not count."""
    problems = _ci(
        ('["3.11", "3.12"]', '["3.12"]  # "3.11" left to prepush'),
        (RUN_CI, "        # run: make ci (too slow for now)\n        run: make lint\n"),
    )
    assert "ci.yml has no step that runs `make ci`" in problems
    problems = _ci(('["3.11", "3.12"]', '["3.12"]  # "3.11" left to prepush'))
    assert problems == ["the `make ci` job's matrix does not name Python 3.11"]


MATRIX = '["3.11", "3.12"]\n'
TIMEOUT = "    timeout-minutes: 10\n"
SETUP = "        run: make setup\n"
UV_ENV = "      UV_PYTHON: ${{ matrix.python-version }}\n"
UV_WITH = "          python-version: ${{ matrix.python-version }}\n"
NO_UV_ENV = (UV_ENV, "      OTHER: x\n")
NO_UV_WITH = (UV_WITH, "          enable-cache: false\n")
STEP_UV_ENV = "        env:\n          UV_PYTHON: ${{ matrix.python-version }}\n"
STEP_OTHER_UV = '        env:\n          UV_PYTHON: "3.12"\n'
EXCLUDE = '        exclude:\n          - python-version: "3.11"\n'
DECOY = (
    "        run: make lint\n      - uses: some/action@v1\n        with:\n          run: make ci\n"
)
NO_PUSH = ("  push:\n    branches: [main]\n", "")
NO_PR = ("  pull_request:\n    branches: [main]\n", "")


@pytest.mark.parametrize(
    ("edits", "problem"),
    [
        ([(RUN_CI, RUN_CI + "        if: false\n")], "step sets if"),
        ([(RUN_CI, RUN_CI + "        continue-on-error: true\n")], "step sets continue-on-error"),
        ([(RUN_CI, RUN_CI + "        working-directory: other\n")], "step sets working-directory"),
        ([(TIMEOUT, TIMEOUT + "    if: false\n")], "job sets if"),
        ([(MATRIX, MATRIX + EXCLUDE)], "matrix excludes"),
        ([NO_UV_ENV, NO_UV_WITH], "does not pass matrix.python-version"),
        ([NO_UV_ENV, NO_UV_WITH, (SETUP, SETUP + STEP_UV_ENV)], "does not pass"),
        ([(RUN_CI, RUN_CI + STEP_OTHER_UV)], "UV_PYTHON to something else"),
        ([(RUN_CI, DECOY)], "is not the run command of a step"),
        ([NO_PUSH, NO_PR], "does not run on pushes to main"),
    ],
)
def test_g3_refuses_a_workflow_that_skips_or_weakens_make_ci(
    edits: list[tuple[str, str]], problem: str
) -> None:
    problems = _ci(*edits)
    assert any(problem in p for p in problems), problems


ALL_CI = "lint typecheck test demo secrets-scan claimcheck freshness prereg-verify"
# Each check as a phony target with a recipe of its own, as G3 requires (D-070).
CHECK_RULES = f".PHONY: ci {ALL_CI}\n" + "".join(f"{t}:\n\t@echo {t}\n" for t in ALL_CI.split())


def _make_ci(root: Path, makefile: str) -> tuple[list[str], list[str]]:
    """make_ci_problems for ``makefile``, read through make's own database."""
    (root / "Makefile").write_text(makefile)
    return ship_check.make_ci_problems(ship_check.make_database(root, ship_check.clean_env()))


@pytest.mark.parametrize(
    "makefile",
    [
        f"ci: {ALL_CI}\n",
        "ci: lint typecheck test demo \\\n    secrets-scan claimcheck freshness prereg-verify\n",
        f"CHECKS := {ALL_CI}\nci: $(CHECKS)\n",
        "ci: lint typecheck test demo\nci: secrets-scan claimcheck freshness prereg-verify\n",
        f"MAKEFLAGS += -k\nci: {ALL_CI}  # every check\n",
        f"MAKEFLAGS += --no-print-directory -j4 -Otarget\nci: {ALL_CI}\n",
        f"ci: {ALL_CI}\ntest-unit:\n\t-rm -f .coverage\n",
    ],
)
def test_g3_reads_the_ci_rule_as_make_does(tmp_path: Path, makefile: str) -> None:
    """D-069: wrapped lines, variables, and split rules count as make merges them; a long make
    option is not read as flag letters, and a target that is not a check may ignore errors."""
    prereqs, problems = _make_ci(tmp_path, makefile + CHECK_RULES)
    assert set(ship_check.CI_TARGETS) <= set(prereqs) and problems == []


def test_g3_reads_a_wrapped_recipe_line_as_one_command(tmp_path: Path) -> None:
    """D-070: a tab-indented continuation of a check's command is not an error-ignoring line."""
    wrapped = CHECK_RULES.replace("test:\n\t@echo test\n", "test:\n\t@echo run \\\n\t\t--cov\n")
    assert wrapped != CHECK_RULES
    prereqs, problems = _make_ci(tmp_path, f"ci: {ALL_CI}\n" + wrapped)
    assert set(ship_check.CI_TARGETS) <= set(prereqs) and problems == []


@pytest.mark.parametrize(
    ("makefile", "problem"),
    [
        (f"# a note \\\nci: {ALL_CI}\nci: lint\n", "does not run"),
        (f"ifeq (1,0)\nci: {ALL_CI}\nendif\nci: lint\n", "does not run"),
        (f"define X\nci: {ALL_CI}\nendef\nci: lint\n", "does not run"),
        (f"ci: lint ; @true {ALL_CI}\n", "does not run"),
        (f"ci: lint\nci: CHECKS = {ALL_CI}\n", "does not run"),
        (f"ifeq ($(MAKECMDGOALS),ci)\nci: lint\nelse\nci: {ALL_CI}\nendif\n", "does not run"),
        (f"ifeq ($(CI),true)\nci: lint\nelse\nci: {ALL_CI}\nendif\n", "does not run"),
        (f"ci: {ALL_CI}\n.IGNORE:\n", "sets .IGNORE"),
        (f".ONESHELL:\nci: {ALL_CI}\n", "sets .ONESHELL"),
        (f"MAKEFLAGS += -i\nci: {ALL_CI}\n", "sets make's -i flag"),
        (f"MAKEFLAGS += --dry-run\nci: {ALL_CI}\n", "sets make's -n flag"),
        (f"SHELL := /bin/true\nci: {ALL_CI}\n", "sets SHELL"),
        (f"ci: {ALL_CI}\nlint: SHELL = /bin/true\n", "sets SHELL"),
        (f"%: .SHELLFLAGS = -c true\nci: {ALL_CI}\n", "sets .SHELLFLAGS"),
        (f"ci: {ALL_CI}\nlint:\n\t-ruff check .\n", "recipe line of lint ignores"),
        (f"ci: {ALL_CI}\ntest:\n\t@echo run\n\t@ -pytest\n", "recipe line of test ignores"),
        # D-070: every word of MAKEFLAGS, other ways to set the shell, and what forges the reading.
        (f"override MAKEFLAGS += --ignore-errors\nci: {ALL_CI}\n", "sets make's -i flag"),
        (f"override MAKEFLAGS := -k -i\nci: {ALL_CI}\n", "sets make's -i flag"),
        (f"override MAKEFLAGS += -k\nci: {ALL_CI}\n", "overrides MAKEFLAGS"),
        (f"define .SHELLFLAGS\n-c true\n\nendef\nci: {ALL_CI}\n", "sets .SHELLFLAGS"),
        (f".RECIPEPREFIX = >\nci: {ALL_CI}\nlint:\n>-ruff check .\n", "sets .RECIPEPREFIX"),
        (f".RECIPEPREFIX = >\nci: {ALL_CI}\nlint:\n>-ruff check .\n", "of lint ignores"),
        (f"export UV_PYTHON := 3.12\nci: {ALL_CI}\n", "sets UV_PYTHON"),
        (f"ci: {ALL_CI}\nl%: RUN := true\n", "sets a pattern-specific variable"),
        (f"ci: NOTE := x\nci: {ALL_CI}\n", "sets a variable for ci alone"),
        # A multi-line value printed inside ci's block forges a rule there; it is refused.
        (
            f"define NOTE\nchecks:\nci: {ALL_CI}\nendef\nci: NOTE := $(NOTE)\nci: lint\n",
            "sets a variable for ci alone",
        ),
        (f"define NOTE\nx\ny\nendef\nci: {ALL_CI}\n", "sets a multi-line variable"),
        (f"ci: {ALL_CI}\n" + CHECK_RULES.replace("secrets-scan:", "scan:"), "secrets-scan is not"),
        (f"ci: {ALL_CI}\n" + CHECK_RULES.replace(" freshness", ""), "freshness is not a phony"),
        # Recipe text printed as written cannot add a prerequisite or a phony mark.
        (f"ci: lint\n\t@echo checks \\\nci: {ALL_CI}\n" + CHECK_RULES, "does not run"),
        (
            f"ci: {ALL_CI}\n"
            + CHECK_RULES.replace(" freshness", "")
            + "freshness:\n\t@echo \\\n#  Phony target (prerequisite of .PHONY).\n",
            "freshness is not a phony",
        ),
    ],
)
def test_g3_refuses_a_makefile_that_lets_a_check_fail_quietly(
    tmp_path: Path, makefile: str, problem: str
) -> None:
    """D-069: a decoy rule, an ignored error, or a shell that runs nothing does not pass."""
    prereqs, problems = _make_ci(tmp_path, makefile)
    missing = [t for t in ship_check.CI_TARGETS if t not in prereqs]
    found = ([f"make ci does not run {', '.join(missing)}"] if missing else []) + problems
    assert any(problem in p for p in found), found


def test_g3_passes_the_real_makefile_and_pins_both_reviewed_files(tmp_path: Path) -> None:
    root = TOOLS.parent
    real = tmp_path / "real"
    real.mkdir()
    shutil.copy(root / "Makefile", real / "Makefile")  # read away from the working tree (D-070)
    prereqs, problems = ship_check.make_ci_problems(
        ship_check.make_database(real, ship_check.clean_env())
    )
    assert prereqs == list(ship_check.CI_TARGETS) and problems == []
    assert ship_check.sha256_file(root / ".github/workflows/ci.yml") == (
        ship_check.CI_WORKFLOW_SHA256
    )
    assert ship_check.sha256_file(root / "Makefile") == ship_check.MAKEFILE_SHA256
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    ci = tmp_path / ".github" / "workflows" / "ci.yml"
    commented = "ci: lint typecheck test demo secrets-scan # claimcheck freshness prereg-verify\n"
    (tmp_path / "Makefile").write_text(commented)
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, ship_check.clean_env(), [])
    ci.write_text(CI_YML)
    with pytest.raises(ship_check.GateError, match="claimcheck, freshness, prereg-verify"):
        ship_check.g3(ctx)
    ci.write_text(CI_YML.replace("timeout-minutes: 10", "timeout-minutes: 11"))
    assert ship_check.ci_workflow_problems(ci.read_text()) == []  # the reader passes it...
    with pytest.raises(ship_check.GateError, match="is not the file G3 pins"):
        ship_check.g3(ctx)  # ...but only the pinned file passes the pin
    # D-070: make reads a GNUmakefile first, and a Makefile that hides a failure where the
    # database cannot show it passes the reading but not the pin.
    ci.write_text(CI_YML)
    makefile = (root / "Makefile").read_text()
    (tmp_path / "Makefile").write_text(makefile)
    (tmp_path / "GNUmakefile").write_text("include Makefile\n.ONESHELL:\n")
    with pytest.raises(ship_check.GateError, match="has a GNUmakefile"):
        ship_check.g3(ctx)
    (tmp_path / "GNUmakefile").unlink()
    weakened = makefile.replace("ruff check .", "ruff check . || true", 1)
    assert weakened != makefile
    (tmp_path / "Makefile").write_text(weakened)
    prereqs, problems = ship_check.make_ci_problems(
        ship_check.make_database(tmp_path, ship_check.clean_env())
    )
    assert prereqs == list(ship_check.CI_TARGETS) and problems == []
    with pytest.raises(ship_check.GateError, match=r"Makefile \(sha256 .*G3 pins"):
        ship_check.g3(ctx)


def test_the_gates_run_make_without_inherited_make_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-070: `make -i ship-check` must not pass -i to the `make ci` that G3 runs."""
    for key, value in (("MAKEFLAGS", "i"), ("MAKELEVEL", "1"), ("MAKEFILES", "x.mk")):
        monkeypatch.setenv(key, value)
    env = ship_check.clean_env()
    assert not set(ship_check.MAKE_ENV) & set(env)


def test_g13_counts_the_words_a_reader_sees() -> None:
    """N47: claim markers are HTML comments, which do not render, so they are not words."""
    text = "a <!-- claim:e2.tb2.top.diff -->1 b\n```bash\nmake demo now\n```\nc <!-- note\nhere -->"
    assert ship_check.report_words(text) == 4


def test_the_api_reference_is_what_apidoc_generates() -> None:
    """N44: docs/api/evalstats.md is generated, so a stale copy fails here (run `make apidoc`)."""
    apidoc = load("apidoc")
    text = apidoc.render()
    assert (TOOLS.parent / "docs" / "api" / "evalstats.md").read_text() == text
    # The validating constructors are classmethods, and the readers' entries cite their modules.
    assert "- classmethod `from_frame(" in text and "- classmethod `from_records(" in text
    for reader in ("harbor", "inspect", "swebench"):
        assert f"### Module `evalstats.adapters.{reader}`" in text


REVIEW_DATE = "2026-12-24T15:00:00Z"


def _review_repo(root: Path) -> Callable[..., str]:
    """A scratch repository with this repository's budget.toml, whose daily review cap the
    review count reads (D-071)."""
    shutil.copy(TOOLS.parent / "budget.toml", root / "budget.toml")
    return _scratch_repo(root)


def _log_review_run(root: Path, ts: str, kind: str = "review_run") -> None:
    """Append a review run to a scratch repository's usage ledger."""
    usage = root / "artifacts" / "usage"
    usage.mkdir(parents=True, exist_ok=True)
    with (usage / "ledger.jsonl").open("a") as fh:
        fh.write(json.dumps({"kind": kind, "label": "test", "ts": ts}) + "\n")


def _scratch_repo(root: Path) -> Callable[..., str]:
    """A git repository in ``root`` with no user or system config, and a runner for it."""
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "PATH": "/usr/bin:/bin",
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True, env=env
        ).stdout.strip()

    git("init", "-q")
    return git


def test_a_review_run_is_logged_or_refused_by_the_days_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-068: one reviewer run per UTC day at cap_share 0.2, counted in both ledgers."""
    monkeypatch.delenv("CAP_SHARE", raising=False)
    shutil.copy(TOOLS.parent / "budget.toml", tmp_path / "budget.toml")
    review = load("review")
    review.REPO = tmp_path
    morning = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
    ok, line = review.log_run("release review of abc", now=morning)
    assert ok and line == "REVIEW-RUN: LOGGED (1 of 1 on 2026-12-24)"
    ok, line = review.log_run("second review", now=morning + timedelta(hours=14, minutes=59))
    assert not ok and line == "REVIEW-RUN: REFUSED (1 of 1 review runs logged on 2026-12-24)"
    assert review.log_run("   ", now=morning + timedelta(days=1)) == (
        False,
        "REVIEW-RUN: REFUSED (no label)",
    )
    usage = tmp_path / "artifacts" / "usage"
    (usage / "ledger-claude.jsonl").write_text(
        json.dumps({"kind": "review_run", "ts": "2026-12-25T01:00:00+00:00"}) + "\n"
    )
    ok, _ = review.log_run("next day", now=morning + timedelta(days=1))
    assert not ok  # the Claude slice's ledger counts too
    ok, _ = review.log_run("the day after", now=morning + timedelta(days=2))
    assert ok
    logged = [json.loads(ln) for ln in (usage / "ledger.jsonl").read_text().splitlines()]
    assert [e["label"] for e in logged] == ["release review of abc", "the day after"]
    assert logged[0]["ts"] == "2026-12-24T09:00:00+00:00" and logged[0]["kind"] == "review_run"
    budget = load("budget")
    caps = budget.load_caps(tmp_path / "budget.toml")
    lines, within = budget.check(budget.effective_caps(caps, budget.cap_share(caps, None)), logged)
    assert within, lines


def test_a_review_must_name_a_full_commit_id(tmp_path: Path) -> None:
    """B8: HEAD is its own ancestor and its diff with HEAD is empty, so it would cover any code."""
    git = _review_repo(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "gate.py").write_text("x = 1\n")
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    git("add", "-A")
    git("commit", "-q", "-m", "reviewed")
    reviewed = git("rev-parse", "HEAD")
    (tmp_path / "src" / "gate.py").write_text("x = 2\n")
    git("commit", "-q", "-am", "changed after the review")
    head = git("rev-parse", "HEAD")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    ship = {"verdict": "SHIP", "blocking": [], "non_blocking": [], "date": REVIEW_DATE}
    symbolic = ("HEAD", "HEAD~0", git("branch", "--show-current"), reviewed[:12])
    for ref in (*symbolic, reviewed.upper(), "0" * 40, f" {reviewed}"):
        verdict, problems = review.validate(ship | {"reviewed_commit": ref})
        assert verdict == "REVIEW: STALE" and "not a full commit id" in problems[0], ref
        assert not ship_check.full_commit_id(tmp_path, ref), ref
    verdict, problems = review.validate(ship | {"reviewed_commit": reviewed})
    assert verdict == "REVIEW: STALE" and "src/gate.py" in problems[0]
    assert ship_check.full_commit_id(tmp_path, reviewed)
    assert review.validate(ship | {"reviewed_commit": head}) == ("REVIEW: SHIP", [])
    (tmp_path / "artifacts" / "review").mkdir(parents=True)
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])
    for ref in symbolic:
        latest.write_text(json.dumps(ship | {"reviewed_commit": ref}))
        with pytest.raises(ship_check.GateError, match="not a full commit id"):
            ship_check.g12(ctx)


def test_a_review_item_without_an_id_is_not_listed_as_the_word_none(tmp_path: Path) -> None:
    """N42: str(None) is "None", which a review log can contain as an ordinary word."""
    git = _review_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    log = tmp_path / "docs" / "REVIEW_LOG.md"
    log.write_text("# Review log\n\nNone found anything broken.\n\n- N1: listed.\n")
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    git("add", "-A")
    git("commit", "-q", "-m", "log")
    head = git("rev-parse", "HEAD")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = log
    base = {"reviewed_commit": head, "verdict": "SHIP", "blocking": [], "date": REVIEW_DATE}
    listed = base | {"non_blocking": [{"id": "N1", "title": "listed"}]}
    assert review.validate(listed) == ("REVIEW: SHIP", [])
    unnamed = ({"title": "no id"}, {"id": None, "title": "x"}, {"id": "", "title": "x"}, "N1")
    for item in (*unnamed, {"id": "None", "title": "x"}):
        verdict, problems = review.validate(base | {"non_blocking": [item]})
        assert verdict == "REVIEW: STALE" and "is not an issue id" in problems[0], item
    (tmp_path / "artifacts" / "review").mkdir(parents=True)
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])
    for item in unnamed:
        latest.write_text(json.dumps(base | {"non_blocking": [item]}))
        with pytest.raises(ship_check.GateError, match="not an issue id"):
            ship_check.g12(ctx)


def test_a_review_needs_a_logged_run_in_the_reviewed_commit(tmp_path: Path) -> None:
    """D-069: a review is current only if the commit it names logs a run on the review's day."""
    git = _review_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "REVIEW_LOG.md").write_text("# Review log\n")
    _log_review_run(tmp_path, "2026-12-23T23:00:00+00:00")  # the day before
    _log_review_run(tmp_path, "2026-12-24T10:00:00+00:00", kind="agent_run")
    git("add", "-A")
    git("commit", "-q", "-m", "no review run on the review's day")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    (tmp_path / "artifacts" / "review").mkdir(parents=True)
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])

    def verdicts(date: object) -> tuple[str, list[str]]:
        data = {"verdict": "SHIP", "blocking": [], "non_blocking": [], "date": date}
        data["reviewed_commit"] = git("rev-parse", "HEAD")
        latest.write_text(json.dumps(data))
        return review.validate(data)

    verdict, problems = verdicts(REVIEW_DATE)
    assert verdict == "REVIEW: STALE" and problems == [
        "the reviewed commit logs no review run on 2026-12-24 (D-069)"
    ]
    with pytest.raises(ship_check.GateError, match="logs no review run on 2026-12-24"):
        ship_check.g12(ctx)
    for date in (None, "yesterday"):
        verdict, problems = verdicts(date)
        assert "is not a readable timestamp" in problems[0]
        with pytest.raises(ship_check.GateError, match="is not a timestamp"):
            ship_check.g12(ctx)
    # Logged but not committed: the reviewed commit does not hold it.
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    assert verdicts(REVIEW_DATE)[0] == "REVIEW: STALE"
    git("commit", "-q", "-am", "log the review run")
    assert verdicts(REVIEW_DATE) == ("REVIEW: SHIP", [])
    # A time with an offset counts on its UTC day: 01:00 on the 25th at +05:30 is the 24th in UTC.
    assert verdicts("2026-12-25T01:00:00+05:30")[0] == "REVIEW: SHIP"
    assert verdicts("2026-12-25T06:00:00+05:30")[0] == "REVIEW: STALE"


def test_the_reviewer_checks_that_head_logs_an_unused_run_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-069: the main session logs and commits the run; the reviewer's first step only reads,
    and a run that a review dated that day already used does not cover a second review."""
    monkeypatch.delenv("CAP_SHARE", raising=False)
    git = _scratch_repo(tmp_path)
    shutil.copy(TOOLS.parent / "budget.toml", tmp_path / "budget.toml")
    _log_review_run(tmp_path, "2026-12-23T09:00:00+00:00", kind="agent_run")
    git("add", "-A")
    git("commit", "-q", "-m", "start")
    review = load("review")
    review.REPO = tmp_path
    now = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
    assert review.check_run(now) == (
        False,
        "REVIEW-RUN: NOT LOGGED (HEAD logs no review run on 2026-12-24)",
    )
    ok, line = review.log_run("release review of HEAD", now=now)
    assert ok and line == "REVIEW-RUN: LOGGED (1 of 1 on 2026-12-24)"
    ok, line = review.check_run(now)
    assert not ok and "a change HEAD does not hold" in line
    git("commit", "-q", "-am", "log the review run")
    assert review.check_run(now) == (True, "REVIEW-RUN: LOGGED AT HEAD (1 of 1 on 2026-12-24)")
    assert not review.check_run(now + timedelta(days=1))[0]
    # The review uses the run: written but not committed, then committed, it leaves none.
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    latest.parent.mkdir(parents=True)
    head = git("rev-parse", "HEAD")
    latest.write_text(json.dumps({"reviewed_commit": head, "date": "2026-12-24T09:05:00Z"}))
    for step in ("written", "committed"):
        if step == "committed":
            git("add", "-A")
            git("commit", "-q", "-m", "bank the BLOCK review")
        ok, line = review.check_run(now + timedelta(hours=6))
        assert not ok and "already use the 1 review runs" in line, step
    assert not review.log_run("second review", now=now + timedelta(hours=6))[0]
    # A run logged on the next day covers a review that day.
    tomorrow = now + timedelta(days=1)
    assert review.log_run("next review", now=tomorrow)[0]
    git("commit", "-q", "-am", "log the next run")
    assert review.check_run(tomorrow)[0]
    _log_review_run(tmp_path, "2026-12-25T10:00:00+00:00")
    git("commit", "-q", "-am", "a second run, over the cap")
    assert review.check_run(tomorrow)[1] == (
        "REVIEW-RUN: NOT LOGGED (2 review runs on 2026-12-25, over the cap of 1)"
    )


def test_one_logged_run_covers_one_review(tmp_path: Path) -> None:
    """D-069: a second review on a day with one logged run is not current, though its commit
    logs a run, because the first review used that run."""
    git = _review_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "REVIEW_LOG.md").write_text("# Review log\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "gate.py").write_text("x = 1\n")
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    git("add", "-A")
    git("commit", "-q", "-m", "log the run")
    first = git("rev-parse", "HEAD")
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    latest.parent.mkdir(parents=True)
    block = {"verdict": "BLOCK", "blocking": [{"id": "B1"}], "non_blocking": []}
    latest.write_text(json.dumps(block | {"reviewed_commit": first, "date": "2026-12-24T09:05Z"}))
    git("add", "-A")
    git("commit", "-q", "-m", "bank the BLOCK review")
    (tmp_path / "src" / "gate.py").write_text("x = 2\n")
    git("commit", "-q", "-am", "fix the blocker")
    fixed = git("rev-parse", "HEAD")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    ship = {"verdict": "SHIP", "blocking": [], "non_blocking": []}
    second = ship | {"reviewed_commit": fixed, "date": "2026-12-24T15:00:00Z"}
    latest.write_text(json.dumps(second))
    git("add", "-A")
    git("commit", "-q", "-m", "bank a second review on the same day")
    problem = "2 reviews are dated 2026-12-24, more than the 1 review runs"
    verdict, problems = review.validate(second)
    assert verdict == "REVIEW: STALE" and any(problem in p for p in problems), problems
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])
    with pytest.raises(ship_check.GateError, match=problem):
        ship_check.g12(ctx)
    # Logged and committed on the next day, a run covers a review dated that day.
    _log_review_run(tmp_path, "2026-12-25T09:00:00+00:00")
    git("commit", "-q", "-am", "log the next run")
    third = ship | {"reviewed_commit": git("rev-parse", "HEAD"), "date": "2026-12-25T09:05Z"}
    latest.write_text(json.dumps(third))
    git("commit", "-q", "-am", "bank the next review")
    assert review.validate(third) == ("REVIEW: SHIP", [])


def test_a_review_version_that_is_not_utf8_still_counts_on_its_date(tmp_path: Path) -> None:
    """D-071: bytes that are not UTF-8 neither stop the count nor hide the version from it."""
    git = _scratch_repo(tmp_path)
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    latest.parent.mkdir(parents=True)
    latest.write_bytes(b'{"reviewed_commit": "x", "date": "2026-12-20T00:00:00Z", "by": "caf\xe9"}')
    git("add", "-A")
    git("commit", "-q", "-m", "bank a review that is not UTF-8")
    review = load("review")
    review.REPO = tmp_path
    assert list(review.banked_reviews("HEAD").values()) == ["2026-12-20"]
    assert list(ship_check.banked_review_days(tmp_path).values()) == ["2026-12-20"]


def test_a_day_over_the_cap_admits_no_more_reviews_than_the_cap(tmp_path: Path) -> None:
    """D-071: on a day that logs more review runs than the daily cap, the reviews dated that day
    count against the cap, so a review from a run beyond it is not current."""
    git = _review_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "REVIEW_LOG.md").write_text("# Review log\n")
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    _log_review_run(tmp_path, "2026-12-24T11:00:00+00:00")  # over the cap of one
    git("add", "-A")
    git("commit", "-q", "-m", "log two runs")
    reviewed = git("rev-parse", "HEAD")
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    latest.parent.mkdir(parents=True)
    ship = {"verdict": "SHIP", "blocking": [], "non_blocking": []}
    first = ship | {"reviewed_commit": reviewed, "date": "2026-12-24T09:05:00Z"}
    latest.write_text(json.dumps(first))
    git("add", "-A")
    git("commit", "-q", "-m", "bank the first review")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    assert review.validate(first) == ("REVIEW: SHIP", [])
    second = ship | {"reviewed_commit": reviewed, "date": "2026-12-24T19:00:00Z"}
    latest.write_text(json.dumps(second))
    git("commit", "-q", "-am", "bank a second review dated that day")
    problem = "2 reviews are dated 2026-12-24, more than the 1 review runs"
    verdict, problems = review.validate(second)
    assert verdict == "REVIEW: STALE" and any(problem in p for p in problems), problems
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])
    with pytest.raises(ship_check.GateError, match=problem):
        ship_check.g12(ctx)


def test_two_different_reviews_of_one_commit_and_date_count_twice(tmp_path: Path) -> None:
    """D-071: reviews are counted by content, so a second review that shares the first one's
    reviewed commit and date still counts, and one review committed twice counts once."""
    git = _review_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "REVIEW_LOG.md").write_text("# Review log\n")
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    git("add", "-A")
    git("commit", "-q", "-m", "log the run")
    same = {"reviewed_commit": git("rev-parse", "HEAD"), "date": "2026-12-24"}
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    latest.parent.mkdir(parents=True)
    issue = {"id": "B1", "title": "t", "where": "w", "evidence": "e"}
    latest.write_text(
        json.dumps({"verdict": "BLOCK", "blocking": [issue], "non_blocking": []} | same)
    )
    git("add", "-A")
    git("commit", "-q", "-m", "bank the BLOCK review")
    ship = {"verdict": "SHIP", "blocking": [], "non_blocking": []} | same
    latest.write_text(json.dumps(ship))
    git("commit", "-q", "-am", "bank a second review with the same commit and date")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    problem = "2 reviews are dated 2026-12-24, more than the 1 review runs"
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])
    for again in (False, True):
        if again:  # the same review committed again, reformatted, still counts once
            latest.write_text(json.dumps(ship, indent=2))
            git("commit", "-q", "-am", "commit the same review again")
        verdict, problems = review.validate(ship)
        assert verdict == "REVIEW: STALE" and any(problem in p for p in problems), problems
        with pytest.raises(ship_check.GateError, match=problem):
            ship_check.g12(ctx)


def test_two_review_runs_at_once_cannot_both_pass_a_cap_of_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-069: the ledger stays locked from the count to the append."""
    import threading

    monkeypatch.delenv("CAP_SHARE", raising=False)
    shutil.copy(TOOLS.parent / "budget.toml", tmp_path / "budget.toml")
    review = load("review")
    review.REPO = tmp_path
    now = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)

    def run(i: int, when: datetime, start: threading.Barrier, results: list[bool]) -> None:
        start.wait()
        results.append(review.log_run(f"run {i}", now=when)[0])

    for trial in range(5):
        start, results = threading.Barrier(4), []
        when = now + timedelta(days=trial)
        threads = [threading.Thread(target=run, args=(i, when, start, results)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) == [False, False, False, True], trial
    ledger = tmp_path / "artifacts" / "usage" / "ledger.jsonl"
    assert len(ledger.read_text().splitlines()) == 5


def test_log_run_fails_closed_and_counts_utc_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D-069: an unreadable ledger or setting refuses the run; offsets count on their UTC day."""
    monkeypatch.delenv("CAP_SHARE", raising=False)
    shutil.copy(TOOLS.parent / "budget.toml", tmp_path / "budget.toml")
    review = load("review")
    review.REPO = tmp_path
    ledger = tmp_path / "artifacts" / "usage" / "ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    row = {"kind": "review_run", "ts": "2026-12-24T01:00:00+05:30"}  # 2026-12-23 in UTC
    ledger.write_text(json.dumps(row) + "\n")
    late = datetime(2026, 12, 23, 20, 0, tzinfo=UTC)
    assert review.log_run("same UTC day", now=late)[0] is False
    assert review.log_run("next UTC day", now=late + timedelta(hours=13))[0] is True
    for bad in ("<<<<<<< HEAD", '["review_run"]', json.dumps({"kind": "review_run"})):
        ledger.write_text(json.dumps(row) + "\n" + bad + "\n")
        assert review.main(["--log-run", "x"]) == 1
        assert capsys.readouterr().out.startswith("REVIEW-RUN: REFUSED ("), bad
    ledger.write_text("")
    monkeypatch.setenv("CAP_SHARE", "0,2")
    assert review.main(["--log-run", "x"]) == 1
    assert capsys.readouterr().out.startswith("REVIEW-RUN: REFUSED (ValueError")
    assert ledger.read_text() == ""
    budget = load("budget")
    caps = budget.effective_caps(budget.load_caps(tmp_path / "budget.toml"), 0.2)
    twice = [row, {"kind": "review_run", "ts": "2026-12-23T19:45:00Z"}]
    lines, ok = budget.check(caps, twice)
    assert not ok and "claude_review_runs_per_day: peak 2/1 on 2026-12-23 EXCEEDED" in lines
    lines, ok = budget.check(caps, [{"kind": "single_call"}])
    assert not ok and "ledger entries without a readable timestamp: 1" in lines


def test_review_validate_prints_a_verdict_for_any_latest_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D-069: a malformed review file ends in a verdict line, not a traceback."""
    git = _scratch_repo(tmp_path)
    (tmp_path / "README.md").write_text("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "start")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    review.LATEST = tmp_path / "latest.json"
    head = git("rev-parse", "HEAD")
    base = {"reviewed_commit": head, "verdict": "SHIP", "date": REVIEW_DATE}
    shapes = [
        base | {"blocking": None, "non_blocking": []},
        base | {"blocking": [], "non_blocking": None},
        base | {"verdict": "BLOCK", "blocking": ["B1: a blocker"], "non_blocking": 7},
        [],
        None,
        "SHIP",
    ]
    for shape in shapes:
        review.LATEST.write_text(json.dumps(shape))
        assert review.main(["--validate"]) == 1
        assert capsys.readouterr().out.splitlines()[-1] == "REVIEW: STALE", shape
    review.LATEST.write_text("{not json")
    assert review.main(["--validate"]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "REVIEW: STALE"
    latest = tmp_path / "artifacts" / "review" / "latest.json"
    latest.parent.mkdir(parents=True)
    latest.write_text(json.dumps(shapes[0]))
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [])
    with pytest.raises(ship_check.GateError, match="blocking is not a list"):
        ship_check.g12(ctx)
    latest.write_text(json.dumps(base | {"blocking": [{"id": "B1"}], "non_blocking": []}))
    with pytest.raises(ship_check.GateError, match="lists 1 blocking issues"):
        ship_check.g12(ctx)


def test_review_validate_ends_with_a_verdict_for_extreme_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D-069: an out-of-range date, a lone surrogate, or deep nesting ends in STALE, not a crash."""
    git = _review_repo(tmp_path)
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    git("add", "-A")
    git("commit", "-q", "-m", "log the run")
    review = load("review")
    review.REPO = tmp_path
    review.REVIEW_LOG = tmp_path / "docs" / "REVIEW_LOG.md"
    review.LATEST = tmp_path / "latest.json"
    head = git("rev-parse", "HEAD")
    base = {"reviewed_commit": head, "verdict": "SHIP", "blocking": [], "non_blocking": []}
    texts = [
        json.dumps(base | {"date": "0001-01-01T00:00:00+05:00"}),
        json.dumps(base | {"date": "9999-12-31T23:00:00-05:00"}),
        "[" * 100_000 + "]" * 100_000,
    ]
    for text in texts:
        review.LATEST.write_text(text)
        assert review.main(["--validate"]) == 1
        assert capsys.readouterr().out.splitlines()[-1] == "REVIEW: STALE", text[:60]
    # A lone surrogate in a free-text field prints escaped; the review is otherwise current.
    review.LATEST.write_text(json.dumps(base | {"date": REVIEW_DATE, "reviewer": "\ud800"}))
    assert review.main(["--validate"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "REVIEW: SHIP" and "\\ud800" in out[1]
    budget = load("budget")
    caps = budget.effective_caps(budget.load_caps(TOOLS.parent / "budget.toml"), 0.2)
    lines, ok = budget.check(caps, [{"kind": "agent_run", "ts": "0001-01-01T00:00:00+05:00"}])
    assert not ok and "ledger entries without a readable timestamp: 1" in lines


def test_check_run_sees_ledger_changes_the_diff_hides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-069: a staged, assume-unchanged, or excluded ledger change stops the review."""
    monkeypatch.delenv("CAP_SHARE", raising=False)
    git = _scratch_repo(tmp_path)
    shutil.copy(TOOLS.parent / "budget.toml", tmp_path / "budget.toml")
    _log_review_run(tmp_path, "2026-12-24T09:00:00+00:00")
    git("add", "-A")
    git("commit", "-q", "-m", "log the run")
    review = load("review")
    review.REPO = tmp_path
    now = datetime(2026, 12, 24, 10, 0, tzinfo=UTC)
    assert review.check_run(now)[0]
    ledger = tmp_path / "artifacts" / "usage" / "ledger.jsonl"
    committed = ledger.read_bytes()
    _log_review_run(tmp_path, "2026-12-24T09:30:00+00:00")
    git("add", "artifacts/usage/ledger.jsonl")
    ledger.write_bytes(committed)  # staged, with the working tree back to HEAD's bytes
    assert not review.check_run(now)[0]
    git("reset", "-q")
    assert review.check_run(now)[0]
    git("update-index", "--assume-unchanged", "artifacts/usage/ledger.jsonl")
    _log_review_run(tmp_path, "2026-12-24T09:30:00+00:00")
    assert not review.check_run(now)[0]
    git("update-index", "--no-assume-unchanged", "artifacts/usage/ledger.jsonl")
    ledger.write_bytes(committed)
    assert review.check_run(now)[0]
    (tmp_path / ".git" / "info" / "exclude").write_text("ledger-claude.jsonl\n")
    claude = tmp_path / "artifacts" / "usage" / "ledger-claude.jsonl"
    claude.write_text(json.dumps({"kind": "review_run", "ts": "2026-12-24T09:45:00Z"}) + "\n")
    assert not review.check_run(now)[0]


def test_a_drift_that_git_cannot_compute_is_not_no_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """D-069: a failed git diff must not read as a review with no changes since."""
    review = load("review")
    real = review._git

    def fake(*args: str) -> tuple[int, str]:
        return (128, "") if args[0] == "diff" else real(*args)

    monkeypatch.setattr(review, "_git", fake)
    with pytest.raises(RuntimeError, match="git diff exited 128"):
        review.drift("a" * 40, "b" * 40)


def test_stamped_rows_must_postdate_their_plan(tmp_path: Path) -> None:
    import json
    from datetime import UTC, datetime

    raw = tmp_path / "artifacts" / "e0" / "raw"
    raw.mkdir(parents=True)
    early = {
        "env": "e" * 16,
        "analysis": "a" * 16,
        "src_dirty": False,
        "at": "2026-11-10T00:00:00+00:00",
    }
    late = {**early, "at": "2026-11-12T00:00:00+00:00"}
    frozen = datetime(2026, 11, 11, 4, 21, 42, tzinfo=UTC)

    def write(stamp: dict[str, object]) -> None:
        rows = [
            {"i": i, "lo": 0.0, "hi": 1.0, "truth": 0.5, "hit": None, "stamp": stamp}
            for i in range(2)
        ]
        (raw / "C-x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    ctx = _ctx(tmp_path)
    kw = {"env": "e" * 16, "code": "a" * 16, "frozen": frozen}
    write(late)
    assert ship_check.raw_covered(ctx, "C-x", 2, **kw) == 2
    write(early)
    with pytest.raises(ship_check.GateError, match="before its preregistration was frozen"):
        ship_check.raw_covered(ctx, "C-x", 2, **kw)
