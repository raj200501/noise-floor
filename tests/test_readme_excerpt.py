"""tools/readme_excerpt.py: the README quickstart's output excerpt is current and labeled synthetic.

The excerpt comes from `evalstats report` on the synthetic demo fixture (planted effects, not
model results); README.md shows it in a `text from=` block that claimcheck compares with the file.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load() -> ModuleType:
    path = ROOT / "tools" / "readme_excerpt.py"
    spec = importlib.util.spec_from_file_location("tools_readme_excerpt", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rx = load()


def test_the_banked_excerpt_is_current(capsys: pytest.CaptureFixture[str]) -> None:
    before = rx.OUT.stat().st_mtime_ns
    assert rx.main(["--check"]) == 0
    out = capsys.readouterr().out.strip()
    assert out == "README-EXCERPT: PASS artifacts/demo/readme-excerpt.txt"
    assert rx.OUT.stat().st_mtime_ns == before  # --check writes nothing


def test_check_fails_on_a_stale_file_and_writing_fixes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(rx, "REPO", tmp_path)
    monkeypatch.setattr(rx, "OUT", tmp_path / "artifacts" / "demo" / "readme-excerpt.txt")
    monkeypatch.setattr(rx, "report_text", lambda: REPORT)
    assert rx.main(["--check"]) == 1  # missing
    assert rx.main([]) == 0 and rx.OUT.read_text() == rx.excerpt(REPORT)
    assert rx.main(["--check"]) == 0
    rx.OUT.write_text(rx.OUT.read_text().replace("0.658", "0.659"))
    assert rx.main(["--check"]) == 1
    assert "README-EXCERPT: FAIL" in capsys.readouterr().out


REPORT = """# Confidence report: leaderboard

**Synthetic data.** The rows are marked synthetic; these are not model results.

Input: a results table; 2 entries, 3 tasks, 6 runs.

2 entries on the 3 tasks every entry attempted; 95% simultaneous rank intervals.

| Rank | Entry | Score | Rank interval | Could rank first |
|---:|---|---:|:---:|:---:|
| 1 | synth-a | 0.658 | 1 to 2 | yes |
| 2 | synth-b | 0.500 | 1 to 2 | yes |

## Adjacent orderings

0 of 1 adjacent orderings are supported: their paired 95% interval excludes zero.

| Higher | Lower | Gap | Interval | Supported |
|---|---|---:|:---:|:---:|
| synth-a | synth-b | +0.158 | [-0.100, +0.400] | no |
"""


def test_the_excerpt_keeps_the_label_the_ranks_and_the_orderings() -> None:
    lines = rx.excerpt(REPORT).splitlines()
    assert lines[0] == rx.SYNTHETIC_NOTE  # labeled synthetic in its first line
    assert lines[2].startswith("| Rank |") and lines[6] == ""
    assert lines[7].startswith("0 of 1 adjacent orderings")
    assert lines[-1].startswith("| synth-a | synth-b |")
    assert not any(ln.startswith(("Input:", "#")) for ln in lines)


@pytest.mark.parametrize(
    ("cut", "message"),
    [
        (rx.SYNTHETIC_NOTE + "\n", "synthetic"),
        ("## Adjacent orderings\n", "Adjacent orderings"),
    ],
)
def test_a_report_without_its_parts_is_refused(cut: str, message: str) -> None:
    with pytest.raises(rx.ExcerptError, match=message):
        rx.excerpt(REPORT.replace(cut, ""))


def test_readme_shows_the_excerpt_verbatim_after_the_quickstart_command() -> None:
    readme = (ROOT / "README.md").read_text()
    fence = r"^```text from=artifacts/demo/readme-excerpt\.txt\n(.*?)^```$"
    block = re.search(fence, readme, re.M | re.S)
    assert block is not None
    assert block.group(1) == rx.OUT.read_text()
    quickstart = readme[: block.start()]
    assert f"evalstats report {rx.FIXTURE.as_posix()}" in quickstart
