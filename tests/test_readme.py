"""The README's examples run as written: every Python block and every `evalstats` command line.

Inputs are synthetic rows (tests/synth.py), the synthetic demo fixture (fixtures/demo), and the
mock Inspect and Harbor fixtures under tests/fixtures/adapters, written under the file names the
README uses, so these runs are synthetic and mock data, never model results.
"""

import json
import re
import shlex
import shutil
import tomllib
import warnings
from pathlib import Path

import pytest

from evalstats import UnsupportedDesignWarning, cli, paired_difference
from synth import make_results

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS = Path(__file__).resolve().parent / "fixtures" / "adapters"
README = (ROOT / "README.md").read_text()
# A fence's info string can carry attributes after its language (```text from=...).
BLOCKS = re.findall(r"^```([\w-]*)[^\n]*\n(.*?)^```", README, flags=re.S | re.M)
PYTHON = [body for lang, body in BLOCKS if lang == "python"]
COMMANDS = [
    shlex.split(line.split("#", 1)[0].split(">", 1)[0])[1:]
    for lang, body in BLOCKS
    if lang == "bash"
    for line in body.replace("\\\n", " ").splitlines()  # join continued lines
    if line.startswith("evalstats ")
]
MARKER = re.compile(r"<!--.*?-->", re.S)


def rendered_prose() -> str:
    """README text outside code fences, without claim markers, quote markers, or line breaks."""
    prose = re.sub(r"^```.*?^```", "", README, flags=re.S | re.M)
    prose = MARKER.sub("", prose)
    prose = re.sub(r"^\s*>\s?", "", prose, flags=re.M)
    return " ".join(prose.split())


@pytest.fixture
def readme_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The files the README's examples read, in a fresh working directory."""
    monkeypatch.chdir(tmp_path)
    models, p = ("agent-a", "agent-b", "agent-c"), (0.6, 0.5, 0.4)
    make_results(n_tasks=40, runs=3, models=models, p=p).frame.to_csv("my_runs.csv", index=False)
    (tmp_path / "logs").mkdir()
    source = next((ADAPTERS / "inspect" / "json").glob("*.json"))
    for i, model in enumerate(("model-a", "model-b")):
        log = json.loads(source.read_text())
        log["eval"]["model"] = model
        log["eval"]["eval_id"] = f"{log['eval']['eval_id']}-{i}"
        (tmp_path / "logs" / f"log-{i}.json").write_text(json.dumps(log))
    shutil.copytree(ADAPTERS / "harbor" / "jobs" / "2026-10-23__02-00-00", "jobs/my-job")
    shutil.copytree(ROOT / "fixtures" / "demo", "fixtures/demo")  # the quickstart's input
    return tmp_path


def test_the_readme_has_examples_of_both_kinds() -> None:
    assert len(PYTHON) >= 2
    assert {argv[0] for argv in COMMANDS} == set(cli.COMMANDS)  # every subcommand is shown
    assert ["report", "fixtures/demo/synthetic_results.csv"] in COMMANDS  # the quickstart


def test_blocks_are_split_at_their_own_fences() -> None:
    langs = [lang for lang, _ in BLOCKS]
    assert "text" in langs and "mermaid" in langs  # the excerpt and the diagram
    assert all(not body.startswith("```") for _, body in BLOCKS)


@pytest.mark.parametrize("block", PYTHON, ids=[f"python-{i}" for i in range(len(PYTHON))])
def test_python_example_runs(
    block: str, readme_inputs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exec(compile(block, "README.md", "exec"), {"__name__": "readme_example"})
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("argv", COMMANDS, ids=[" ".join(a) for a in COMMANDS])
def test_command_example_runs(
    argv: list[str], readme_inputs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert out.strip()
    if argv[0] == "report":
        assert out.startswith("# Confidence report:") and "## Adjacent orderings" in out
        assert ("## Ambiguous runs" in out) == ("--from" in argv)  # the readers add a status


def test_the_quoted_warning_is_the_one_the_library_emits() -> None:
    # The README quotes the warning for the design of E0's failing cell (synthetic rows here).
    results = make_results(n_tasks=20, runs=1, models=("agent-a", "agent-b"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paired_difference(results, "agent-a", "agent-b", method="bootstrap")
    [message] = [str(w.message) for w in caught if w.category is UnsupportedDesignWarning]
    assert f"UnsupportedDesignWarning: {message}" in rendered_prose()


def test_no_line_starts_with_an_html_comment() -> None:
    # CommonMark starts an HTML block there, so the rest of the line would render as raw HTML.
    prose = re.sub(r"^```.*?^```", "", README, flags=re.S | re.M)
    lead = re.compile(r"^[ \t]*(?:(?:>|[-*+]|\d{1,9}[.)])[ \t]+)*<!--", re.M)
    assert [m.group(0) for m in lead.finditer(prose)] == []


def _slugs(markdown: str) -> set[str]:
    """GitHub's heading anchors: lowercase, punctuation dropped, spaces to hyphens."""
    prose = re.sub(r"^```.*?^```", "", markdown, flags=re.S | re.M)
    return {
        re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
        for h in re.findall(r"^#{1,6} (.+)$", prose, flags=re.M)
    }


def test_relative_links_and_images_resolve() -> None:
    prose = re.sub(r"^```.*?^```", "", README, flags=re.S | re.M)
    targets = re.findall(r"\]\(([^)\s]+)\)", prose)
    local = [t for t in targets if not t.startswith(("http://", "https://", "#"))]
    missing = [t for t in local if not (ROOT / t.split("#", 1)[0]).exists()]
    assert local and missing == []
    anchors = {t[1:] for t in targets if t.startswith("#")}
    assert anchors and sorted(anchors - _slugs(README)) == []
    elsewhere = [t.split("#", 1) for t in local if ".md#" in t]
    assert elsewhere, "the README links into the report"
    broken = [f"{p}#{a}" for p, a in elsewhere if a not in _slugs((ROOT / p).read_text())]
    assert broken == []


def test_the_badges_match_the_package_metadata() -> None:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        project = tomllib.load(fh)["project"]
    tag = "Programming Language :: Python :: "
    versions = [c.removeprefix(tag) for c in project["classifiers"] if c.startswith(tag + "3.")]
    badges = {p.name: p.read_text() for p in sorted((ROOT / "docs" / "badges").glob("*.svg"))}
    joined = " \u00b7 ".join(versions)  # a middle dot between versions
    assert f"<title>python: {joined}</title>" in badges["python.svg"]
    assert f"<title>license: {project['license']}</title>" in badges["license.svg"]
    for name, svg in badges.items():
        assert f"(docs/badges/{name})" in README  # every badge file is shown
        words = re.findall(r">([^<]+)</text>", svg)
        assert words and (name == "python.svg" or not re.search(r"\d", " ".join(words)))
