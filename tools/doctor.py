#!/usr/bin/env python3
"""Environment doctor for noise-floor (`make doctor`).

Detects what this machine can run and which model backends are usable, then
prints a report. It never prints secret values: environment variables are
reported by name only. Standard library only, so it runs before `make setup`:
the billing guard is the client wrapper's own (src/noisefloor/client.py, which
imports only the standard library), loaded by path.

Exit status is 0 whenever the report was produced; usability is in the output.
Use `--json` for machine-readable output (consumed by the client wrapper).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parent.parent
FREE_TIER_KEYS = ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GITHUB_MODELS_TOKEN")


def _load_client() -> ModuleType:
    """src/noisefloor/client.py as a module of its own, without the package installed."""
    name = "_noisefloor_client_for_doctor"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "src" / "noisefloor" / "client.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load src/noisefloor/client.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their defining module here
    spec.loader.exec_module(module)
    return module


# Section 8 billing guard: the client's check, so `make doctor` and the client agree.
CLIENT = _load_client()


def _run(cmd: list[str], timeout: float = 10.0) -> tuple[int, str]:
    """Run a command and return (exit code, combined output); never raises."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def settings_files(env: Mapping[str, str] | None = None) -> list[Path]:
    """The Claude settings files both checks read, `$CLAUDE_CONFIG_DIR`'s included."""
    return list(CLIENT.claude_settings_files(env))


def billing_guard_findings(
    env: Mapping[str, str] | None = None, files: Iterable[Path] | None = None
) -> list[str]:
    """Names of variables or settings that trip the section 8 billing guard.

    The client's check (`noisefloor.client.billing_guard_findings`): guard variables in the
    environment or in a settings file's `env` block, and credential-helper settings
    (`apiKeyHelper`, `awsCredentialExport`, `awsAuthRefresh`, `gcpAuthRefresh`). Names only.
    """
    return list(CLIENT.billing_guard_findings(env, files))


def routing_findings(
    env: Mapping[str, str] | None = None, files: Iterable[Path] | None = None
) -> list[str]:
    """Settings outside the billing guard that could route or remap Claude models.

    `ANTHROPIC_*` variables outside the guard's list (such as alias overrides), in the
    environment or in a settings file's `env` block; guard names are the billing guard's row
    (D-050 revises D-037 item 3). Names only, never values. The Claude slice's runbook asks
    for none (docs/PLAN.md, D-036).
    """
    env = os.environ if env is None else env
    found = sorted(n for n in env if n.startswith("ANTHROPIC_") and not CLIENT.is_guard_name(n))
    for path in dict.fromkeys(settings_files(env) if files is None else files):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        block = data.get("env") if isinstance(data, dict) else None
        if isinstance(block, dict):
            names = [
                str(k)
                for k in block
                if str(k).startswith("ANTHROPIC_") and not CLIENT.is_guard_name(str(k))
            ]
            found += [f"{name} in the env block of {path}" for name in sorted(names)]
    return found


def ram_gb() -> float | None:
    """Total physical memory in GiB, if it can be read."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None
    return round(pages * size / 2**30, 1)


def free_disk_gb(path: Path) -> float:
    """Free disk space in GiB at `path`."""
    return round(shutil.disk_usage(path).free / 2**30, 1)


def load_budget() -> dict[str, Any]:
    """Read budget.toml if present."""
    path = REPO / "budget.toml"
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def probe() -> dict[str, Any]:
    """Collect the environment report."""
    report: dict[str, Any] = {
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": sys.version.split()[0],
        "cpus": os.cpu_count(),
        "ram_gb": ram_gb(),
        "free_disk_gb": free_disk_gb(REPO),
    }
    tools: dict[str, Any] = {}
    for name in (
        "uv",
        "git",
        "make",
        "docker",
        "ollama",
        "Rscript",
        "bwrap",
        "unshare",
        "sandbox-exec",
        "nvidia-smi",
        "claude",
        "llama-server",
    ):
        tools[name] = shutil.which(name)
    report["tools"] = tools

    docker_ok = False
    if tools["docker"]:
        code, _ = _run(["docker", "info"], timeout=15)
        docker_ok = code == 0
    report["docker_daemon"] = docker_ok

    gpu = None
    if tools["nvidia-smi"]:
        code, out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        gpu = out if code == 0 else None
    report["gpu"] = gpu

    r_lme4 = False
    if tools["Rscript"]:
        code, _ = _run(["Rscript", "-e", "library(lme4)"], timeout=30)
        r_lme4 = code == 0
    report["r_lme4"] = r_lme4

    ollama_models: list[str] = []
    if tools["ollama"]:
        code, out = _run(["ollama", "list"], timeout=15)
        if code == 0:
            ollama_models = [ln.split()[0] for ln in out.splitlines()[1:] if ln.strip()]
    report["ollama_models"] = ollama_models

    sandbox = None
    if tools["bwrap"]:
        code, _ = _run(["bwrap", "--ro-bind", "/", "/", "--unshare-net", "true"])
        sandbox = "bwrap" if code == 0 else None
    if sandbox is None and tools["unshare"]:
        code, _ = _run(["unshare", "-rn", "true"])
        sandbox = "unshare-netns" if code == 0 else None
    if sandbox is None and tools["sandbox-exec"]:
        sandbox = "sandbox-exec"
    report["os_sandbox"] = sandbox

    claude_version = None
    if tools["claude"]:
        code, out = _run(["claude", "--version"])
        claude_version = out.splitlines()[0] if code == 0 and out else None
    report["claude_cli_version"] = claude_version
    guard = billing_guard_findings()
    report["billing_guard"] = guard
    report["claude_routing"] = routing_findings()
    # A hosted Claude Code session (CLAUDE_CODE_REMOTE) has no Max-plan login of its own.
    hosted = os.environ.get("CLAUDE_CODE_REMOTE", "").lower() in ("1", "true")
    report["claude_hosted_session"] = hosted
    report["claude_backend_usable"] = bool(claude_version) and not guard

    confirmed = os.environ.get("FREE_TIER_KEYS_CONFIRMED") == "1"
    report["free_tier_confirmed"] = confirmed
    report["free_tier_keys"] = [k for k in FREE_TIER_KEYS if k in os.environ] if confirmed else []

    budget = load_budget()
    cap = budget.get("local_model_max_params_b")
    report["local_model_max_params_b"] = cap
    ram = report["ram_gb"]
    # Rough rule: a 4-bit quantized model needs about 0.75 GiB per billion parameters
    # plus 2 GiB of headroom for the runtime and the OS.
    if ram is not None:
        report["ram_fits_params_b"] = max(0, int((ram - 2) / 0.75))
    floor = budget.get("disk_floor_gb")
    report["disk_floor_gb"] = floor
    report["disk_ok_for_downloads"] = floor is None or report["free_disk_gb"] > floor

    report["local_backend_usable"] = bool(ollama_models) or bool(tools["llama-server"])
    report["git_push_allowed_env"] = os.environ.get("ALLOW_PUSH") == "1"
    report["cap_share"] = os.environ.get("CAP_SHARE")
    return report


def _yes(flag: object) -> str:
    return "yes" if flag else "no"


def render(report: dict[str, Any]) -> str:
    """Human-readable report."""
    tools = report["tools"]
    if report["ollama_models"]:
        ollama = "models: " + ", ".join(report["ollama_models"])
    else:
        ollama = "installed, no models" if tools["ollama"] else "not installed"
    claude = report["claude_cli_version"] or "not found"
    if report["claude_hosted_session"]:
        claude += " (hosted session)"
    guard = report["billing_guard"]
    if report["free_tier_keys"]:
        free = ", ".join(report["free_tier_keys"])
    else:
        free = "confirmed, no keys" if report["free_tier_confirmed"] else "not confirmed (ignored)"
    rows = [
        ("platform", f"{report['platform']}, python {report['python']}"),
        ("cpus / ram", f"{report['cpus']} cpus, {report['ram_gb']} GiB RAM"),
        ("free disk", f"{report['free_disk_gb']} GiB (floor {report['disk_floor_gb']} GiB)"),
        ("docker", f"binary={_yes(tools['docker'])}, daemon={_yes(report['docker_daemon'])}"),
        ("gpu", report["gpu"] or "none"),
        ("R + lme4", _yes(report["r_lme4"])),
        ("os sandbox", report["os_sandbox"] or "none"),
        ("ollama", ollama),
        ("claude cli", claude),
        ("billing guard", "TRIPPED by " + ", ".join(guard) if guard else "clean"),
        (
            "model routing",
            "CHECK " + ", ".join(report["claude_routing"]) if report["claude_routing"] else "clean",
        ),
        ("free tiers", free),
        (
            "ram fits",
            f"about {report.get('ram_fits_params_b', '?')}B params at 4-bit "
            f"(cap {report['local_model_max_params_b']}B)",
        ),
    ]
    backends = [
        ("claude (plan)", "USABLE" if report["claude_backend_usable"] else "UNUSABLE"),
        (
            "local models",
            "USABLE" if report["local_backend_usable"] else "UNUSABLE (no runtime or models yet)",
        ),
        ("free tiers", "USABLE" if report["free_tier_keys"] else "UNUSABLE"),
        (
            "docker suites",
            "USABLE" if report["docker_daemon"] else "UNUSABLE (Docker-free fallback)",
        ),
        ("glmm backend", "lme4 via rpy2" if report["r_lme4"] else "python fallback"),
    ]
    lines = ["noise-floor doctor", ""]
    lines += [f"{label:<15} {value}" for label, value in rows]
    lines += ["", "backends"]
    lines += [f"  {label:<14} {value}" for label, value in backends]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    report = probe()
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
