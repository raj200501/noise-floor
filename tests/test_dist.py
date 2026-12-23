"""What the distributions ship and say about themselves (HYG-07, HYG-09, DOCS-03; D-058).

`uv build` makes the sdist from this checkout and the wheel from that sdist, as a packager would.
The sdist holds only the MIT-licensed library and the metadata files hatchling adds; the wheel
holds the evalstats package and its data files. The metadata links this repository and has no
deprecated license classifier, the package page (docs/evalstats.md) has no result numbers, and
uv.lock, which the analysis-code pin covers, is unchanged and still matches pyproject.toml.
Documents install evalstats from this repository, because the PyPI project of that name is
unrelated.
The examples run here on synthetic rows (tests/synth.py), never model results.
"""

import re
import shlex
import shutil
import subprocess
import tarfile
import tomllib
import zipfile
from email.message import Message
from email.parser import BytesParser
from email.policy import compat32
from pathlib import Path
from typing import Any

import pytest
import yaml

from evalstats import cli
from synth import make_results

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/raj200501/noise-floor"
PAGE = ROOT / "docs" / "evalstats.md"
URL = re.compile(r"(?:git\+)?https?://[^\s)\"'`<>]+")
NAMES_WITH_DIGITS = re.compile(r"\blme4\b")  # the R package's name, not a number
# `pip install` of the name evalstats from a package index, with or without flags and extras;
# `evalstats @ git+...` (a direct reference to this repository) does not match.
INDEX_INSTALL = re.compile(
    r"""pip3?\s+install\s+(?:-\S+\s+)*["']?evalstats(?![\w.-])(?:\[[^\]]*\])?+["']?+(?!\s*@)"""
)
# Records of past defects may quote a wrong command; they are history, not instructions.
RECORDS = frozenset({"docs/BUILD_BRIEF.md", "docs/LOG.md", "docs/REVIEW_LOG.md"})


def _project() -> dict[str, Any]:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        project: dict[str, Any] = tomllib.load(fh)["project"]
    return project


def _uv(*args: str) -> subprocess.CompletedProcess[str]:
    """Run uv from its cache (`make setup` filled it), and online only if that fails."""
    uv = shutil.which("uv")
    assert uv is not None, "uv is required: make setup installs the environment with it"
    proc = subprocess.run(
        [uv, *args, "--offline"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        proc = subprocess.run([uv, *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return proc


def _tracked(*paths: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *paths], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode().split("\0") if p]


def _metadata(wheel: Path) -> Message:
    with zipfile.ZipFile(wheel) as whl:
        name = next(n for n in whl.namelist() if n.endswith(".dist-info/METADATA"))
        return BytesParser(policy=compat32).parsebytes(whl.read(name))


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The sdist and the wheel that `uv build` makes from this checkout."""
    out = tmp_path_factory.mktemp("dist")
    proc = _uv("build", "--quiet", "--out-dir", str(out), str(ROOT))
    assert proc.returncode == 0, proc.stderr[-3000:]
    sdists, wheels = sorted(out.glob("*.tar.gz")), sorted(out.glob("*.whl"))
    assert len(sdists) == 1 and len(wheels) == 1, sorted(p.name for p in out.iterdir())
    return {"sdist": sdists[0], "wheel": wheels[0]}


def test_the_sdist_ships_only_the_library(dist: dict[str, Path]) -> None:
    with tarfile.open(dist["sdist"]) as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
    top = names[0].split("/", 1)[0]
    assert all(n.startswith(f"{top}/") for n in names)
    members = {n.split("/", 1)[1] for n in names}
    # Hatchling adds the project file, the readme, the license, and .gitignore by itself.
    needed = {"PKG-INFO", "pyproject.toml", _project()["readme"], "LICENSE"}
    assert needed <= members
    others = members - needed - {".gitignore"}
    assert sorted(m for m in others if not m.startswith("src/evalstats/")) == []
    assert set(_tracked("src/evalstats")) <= members


def test_the_wheel_ships_the_library_and_its_data(dist: dict[str, Path]) -> None:
    with zipfile.ZipFile(dist["wheel"]) as whl:
        names = set(whl.namelist())
        info = next(n.split("/", 1)[0] for n in names if n.endswith(".dist-info/METADATA"))
        entry_points = whl.read(f"{info}/entry_points.txt").decode()
    package = {n for n in names if not n.startswith(f"{info}/")}
    assert sorted(n for n in package if not n.startswith("evalstats/")) == []
    assert {p.removeprefix("src/") for p in _tracked("src/evalstats")} <= package
    assert {"evalstats/py.typed", "evalstats/data/validity.json"} <= package
    assert f"{info}/licenses/LICENSE" in names
    assert re.search(r"^evalstats = evalstats\.cli:main$", entry_points, re.M)


def test_the_name_and_version_are_the_locked_ones(dist: dict[str, Path]) -> None:
    # A rename or a version bump changes uv.lock, which the analysis-code pin covers (D-058).
    meta = _metadata(dist["wheel"])
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (own,) = [p for p in lock["package"] if p.get("source") == {"editable": "."}]
    assert (meta["Name"], meta["Version"]) == (own["name"], own["version"])


def test_the_metadata_describes_the_library(dist: dict[str, Path]) -> None:
    meta = _metadata(dist["wheel"])
    urls = dict(u.split(", ", 1) for u in meta.get_all("Project-URL", []))
    assert {"Homepage", "Repository", "Issues", "Documentation"} <= set(urls)
    assert all(u == REPO_URL or u.startswith(f"{REPO_URL}/") for u in urls.values())
    assert urls["Documentation"] == f"{REPO_URL}/blob/main/docs/api/evalstats.md"
    for url in urls.values():  # a link to a file in the repository names a file that exists
        if "/blob/main/" in url:
            assert (ROOT / url.split("/blob/main/", 1)[1]).is_file(), url
    assert [k for k in str(meta.get("Keywords", "")).split(",") if k.strip()]
    classifiers = meta.get_all("Classifier", [])
    assert [c for c in classifiers if c.startswith("License ::")] == []  # deprecated by PEP 639
    assert meta["License-Expression"] == "MIT"
    assert any(c.startswith("Development Status ::") for c in classifiers)
    assert meta["Description-Content-Type"] == "text/markdown"
    assert str(meta.get_payload()).strip() == PAGE.read_text().strip()


def test_the_lock_still_matches_the_project() -> None:
    # uv.lock is in the analysis-code pin (noisefloor.provenance.analysis_code): metadata edits
    # in pyproject.toml must leave it valid as committed.
    proc = _uv("lock", "--check")
    assert proc.returncode == 0, proc.stderr[-3000:]
    diff = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "uv.lock"], cwd=ROOT, check=False
    )
    assert diff.returncode == 0, "uv.lock differs from HEAD"


def test_the_package_page_has_no_numbers_and_absolute_links() -> None:
    assert _project()["readme"] == "docs/evalstats.md"
    text = PAGE.read_text()
    prose = NAMES_WITH_DIGITS.sub("", URL.sub("", text))
    assert re.findall(r".{0,30}\d.{0,30}", prose) == []
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links
    assert [link for link in links if not link.startswith(REPO_URL)] == []


def test_the_package_page_examples_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    blocks = re.findall(r"```(\w*)\n(.*?)```", PAGE.read_text(), flags=re.S)
    python = [body for lang, body in blocks if lang == "python"]
    commands = [
        shlex.split(line.split("#", 1)[0].split(">", 1)[0])[1:]
        for lang, body in blocks
        if lang == "bash"
        for line in body.splitlines()
        if line.startswith("evalstats ")
    ]
    assert python and commands
    monkeypatch.chdir(tmp_path)
    models, p = ("agent-a", "agent-b", "agent-c"), (0.6, 0.5, 0.4)
    make_results(n_tasks=40, runs=3, models=models, p=p).frame.to_csv("my_runs.csv", index=False)
    for body in python:
        exec(compile(body, str(PAGE), "exec"), {"__name__": "package_page"})
        assert capsys.readouterr().out.strip()
    for argv in commands:
        assert cli.main(argv) == 0, argv
        assert capsys.readouterr().out.strip()


def test_the_citation_has_a_release_date_and_an_abstract_without_numbers() -> None:
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert cff["cff-version"] == "1.2.0"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(cff["date-released"]))
    assert str(cff["version"]) == _project()["version"]  # updated together at each release
    abstract = str(cff["abstract"])
    assert abstract.strip() and re.findall(r".{0,30}\d.{0,30}", abstract) == []
    assert cff["keywords"] and all(isinstance(k, str) and k.strip() for k in cff["keywords"])
    assert cff["url"] == REPO_URL and cff["repository-code"] == REPO_URL
    assert cff["license"] == _project()["license"]


@pytest.mark.parametrize(
    ("command", "from_index"),
    [
        ("pip install evalstats", True),
        ("pip install -U evalstats", True),
        ("pip3 install evalstats[r]", True),
        ('pip install "evalstats[glmm]"', True),
        ("uv pip install evalstats", True),
        ('pip install "git+https://github.com/raj200501/noise-floor"', False),
        ('pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor"', False),
        ("pip install evalstats @ git+https://github.com/raj200501/noise-floor", False),
        ("pip install zstandard", False),
    ],
)
def test_the_index_install_pattern(command: str, from_index: bool) -> None:
    assert (INDEX_INSTALL.search(command) is not None) is from_index


def test_documents_install_evalstats_from_this_repository() -> None:
    paths = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md")]
    paths += [ROOT / p for p in _tracked("docs", "outbound") if p.endswith((".md", ".py"))]
    hits = sorted(
        {
            f"{path.relative_to(ROOT)}: {m.group(0)}"
            for path in paths
            if path.relative_to(ROOT).as_posix() not in RECORDS
            for m in INDEX_INSTALL.finditer(path.read_text())
        }
    )
    assert hits == []
