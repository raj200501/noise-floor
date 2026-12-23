"""The repository explains itself to newcomers (HYG-08, HYG-11, HYG-12, FI-08).

docs/README.md indexes every document and its links resolve; tools/README.md names every script
in tools/; CHANGELOG.md covers the library's public names and commands and has a section for the
current version; the GitHub settings drafts in outbound/ can be applied as written; and
.gitignore keeps local tool state out of commits without hiding a tracked file.
"""

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import evalstats
import evalstats.adapters
from evalstats import cli

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"\]\(([^)\s]+)\)")
LOCAL_STATE = (
    ".claude/settings.local.json",
    ".claude/scheduled_tasks.lock",
    ".claude/worktrees/some-agent/src/module.py",
    "logs/2026-12-23_task.eval",
    ".vscode/settings.json",
    ".idea/workspace.xml",
)


def _tracked(*paths: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *paths], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode().split("\0") if p]


def test_the_docs_index_links_every_document_and_its_links_resolve() -> None:
    index = ROOT / "docs" / "README.md"
    targets = [
        t.split("#", 1)[0]
        for t in LINK.findall(index.read_text())
        if not t.startswith(("http://", "https://", "#"))
    ]
    assert [t for t in targets if not (index.parent / t).exists()] == []
    linked = {(index.parent / t).resolve() for t in targets}
    entries = sorted({p.split("/")[1] for p in _tracked("docs") if p.count("/") >= 1})
    unindexed = []
    for name in entries:
        path = (ROOT / "docs" / name).resolve()
        if path.is_dir():
            indexed = any(t == path or path in t.parents for t in linked)
        else:
            indexed = path.suffix != ".md" or path.name == "README.md" or path in linked
        if not indexed:
            unindexed.append(name)
    assert unindexed == [], "link each from docs/README.md"


def test_the_tools_readme_names_every_script() -> None:
    text = (ROOT / "tools" / "README.md").read_text()
    scripts = sorted({Path(p).name for p in _tracked("tools")} - {"README.md"})
    assert [s for s in scripts if f"`{s}`" not in text] == [], "add each to tools/README.md"
    named = set(re.findall(r"`([\w-]+\.(?:py|sh))`", text))
    assert sorted(named - set(scripts)) == [], "tools/README.md names scripts not in tools/"


def test_the_changelog_covers_the_interface_and_the_current_version() -> None:
    text = (ROOT / "CHANGELOG.md").read_text()
    names = [n for n in evalstats.__all__ if not n.startswith("__")]
    names += [*evalstats.adapters.__all__, "UnsupportedDesignWarning", *cli.SUBCOMMANDS]
    assert [n for n in names if f"`{n}`" not in text] == [], "list each in CHANGELOG.md"
    with (ROOT / "pyproject.toml").open("rb") as fh:
        version = tomllib.load(fh)["project"]["version"]
    heads = re.findall(r"^## (.+)$", text, re.M)
    assert heads and heads[0].startswith("Unreleased")
    assert any(h.split()[0] == version for h in heads), f"no section for version {version}"


def test_the_github_settings_drafts_can_be_applied_as_written() -> None:
    text = (ROOT / "outbound" / "github-about.md").read_text()
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    about = re.findall(r"^> (.+)$", sections["About"], re.M)
    assert len(about) == 1 and re.findall(r"\d", about[0]) == []
    topics = re.findall(r"`([^`]+)`", sections["Topics"])
    assert 6 <= len(topics) <= 10 and len(set(topics)) == len(topics)
    assert [t for t in topics if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,49}", t)] == []
    assert "First tagged release" in sections


def test_gitignore_keeps_local_tool_state_out(tmp_path: Path) -> None:
    # A scratch repository, so that no machine-local exclude file decides the answer.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "init", "-q", str(tmp_path)], env=env, check=True)
    shutil.copy(ROOT / ".gitignore", tmp_path / ".gitignore")
    proc = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--no-index", *LOCAL_STATE],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sorted(proc.stdout.split()) == sorted(LOCAL_STATE)


def test_gitignore_hides_no_tracked_file() -> None:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--ignored", "--exclude-per-directory=.gitignore"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.split() == []
