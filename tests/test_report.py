"""Figures generated from banked artifacts (synthetic rows here, except where a test reads the
repository's own banked figures and results)."""

import itertools
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from noisefloor import report

NS = {"s": "http://www.w3.org/2000/svg"}
REPO = Path(__file__).resolve().parent.parent
BANKED = REPO / "docs" / "figures"


def test_nice_ticks() -> None:
    assert report.nice_ticks(0.0, 1.0) == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert report.nice_ticks(0.0, 0.07) == [0.0, 0.02, 0.04, 0.06]
    assert report.nice_ticks(3.0, 3.0) == [3.0]


def test_short_label() -> None:
    assert report.short_label("gpt-4o [PncXWJm7ZCY3]") == "gpt-4o [PncX]"
    assert report.short_label("vix__claude-opus-4-7") == "vix__claude-opus-4-7"
    assert report.short_label("a [b]") == "a [b]"


def test_text_width_estimate_and_wrap() -> None:
    assert report.text_px("", 11) == 0
    assert report.text_px("mmm", 10) > report.text_px("iii", 10) > 0
    assert report.text_px("Ab", 15, bold=True) > report.text_px("Ab", 15)
    title = "A long board name (with a source): 3 of 31 adjacent pairs are separated"
    assert report.wrap(title, 400, 15, bold=True) == [  # breaks after the colon first
        "A long board name (with a source):",
        "3 of 31 adjacent pairs are separated",
    ]
    lines = report.wrap(title, 300, 15, bold=True)  # the head alone is too wide here
    assert len(lines) == 3 and " ".join(lines) == title
    assert all(report.text_px(line, 15, bold=True) <= 300 for line in lines)
    short_head = "E1: smallest success-rate gap a paired comparison detects (power 0.8, 5% level)"
    assert report.wrap(short_head, 734, 15, bold=True) == [  # two balanced lines, no stub
        "E1: smallest success-rate gap a paired",
        "comparison detects (power 0.8, 5% level)",
    ]
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    two = report.wrap(words, report.text_px(words, 11) - 10, 11)
    assert two == ["alpha beta gamma delta epsilon", "zeta eta theta iota kappa"]
    many = report.wrap("one two three four five six seven eight", 80, 11)
    assert len(many) > 2 and " ".join(many) == "one two three four five six seven eight"
    assert report.wrap("x" * 80, 50, 11) == ["x" * 80]  # one word too long stays whole
    assert report.wrap("", 10, 11) == [""]


def test_interval_chart_is_valid_svg() -> None:
    rows = [
        report.Row("alpha", 0.5, 0.4, 0.6, note="0.500 [0.400, 0.600]"),
        report.Row("a" * 80, 0.2, None, None),
        report.Row("<b&c>", 1.5, -1.0, 2.0),
    ]
    svg = report.interval_chart(
        rows, title="T & t", subtitle="S", axis_label="x", domain=(0.0, 1.0)
    )
    root = ET.fromstring(svg)
    assert root.find("s:title", NS).text == "T & t"
    assert len(root.findall("s:circle", NS)) == 3
    assert len([e for e in root.findall("s:line", NS) if e.get("class") == "ci"]) == 2
    labels = [e.text for e in root.findall("s:text", NS) if e.get("class") == "label"]
    assert labels[0] == "alpha" and labels[1].endswith("…") and labels[2] == "<b&c>"
    assert report.text_px(labels[1], 11) <= 260 - report.LEFT  # the cut label fits its column
    xs = [float(c.get("cx")) for c in root.findall("s:circle", NS)]
    assert max(xs) <= 760 - 120 - 12  # values outside the domain are clamped to the plot
    assert "prefers-color-scheme: dark" in svg
    with pytest.raises(ValueError, match="hi > lo"):
        report.interval_chart(rows, title="t", subtitle="s", axis_label="x", domain=(0.0, 0.0))


def classes(svg: str, tag: str) -> list[str]:
    return [e.get("class") or "" for e in ET.fromstring(svg).iter(f"{{{NS['s']}}}{tag}")]


@pytest.mark.parametrize(
    ("domain", "zero_lines"),
    [((-1.0, 1.0), 1), ((-0.3, 0.7), 1), ((0.0, 1.0), 0), ((0.2, 0.8), 0), ((-0.5, 0.0), 0)],
)
def test_zero_line_exactly_when_the_axis_spans_zero(
    domain: tuple[float, float], zero_lines: int
) -> None:
    rows = [report.Row("a", 0.1, -0.05, 0.25), report.Row("b", 0.3, 0.2, 0.4)]
    svg = report.interval_chart(rows, title="t", subtitle="s", axis_label="x", domain=domain)
    assert classes(svg, "line").count("zero") == zero_lines
    root = ET.fromstring(svg)
    grid_x = {e.get("x1") for e in root.iter(f"{{{NS['s']}}}line") if e.get("class") == "grid"}
    zero_x = {e.get("x1") for e in root.iter(f"{{{NS['s']}}}line") if e.get("class") == "zero"}
    assert not grid_x & zero_x  # zero is drawn once, in its own style, not also as a grid line
    assert ".zero { stroke: var(--ink2); stroke-width: 1.5; }" in svg


def test_emphasis_accents_some_rows_and_keeps_the_rest_at_full_strength() -> None:
    rows = [
        report.Row("a", 0.0, -0.1, 0.1, note="0.000"),
        report.Row("b", 0.2, 0.1, 0.3, note="+0.200 separated", emphasis=True),
        report.Row("c", 0.05, -0.1, 0.2),
    ]
    legend = ("separated (the interval excludes zero)", "not separated")
    svg = report.interval_chart(
        rows, title="t", subtitle="s", axis_label="x", domain=(-0.5, 0.5), legend=legend
    )
    lines, dots = classes(svg, "line"), classes(svg, "circle")
    assert lines.count("ci em") == 2 and lines.count("ci") == 3  # rows plus one legend key
    assert dots.count("dot em") == 2 and dots.count("dot") == 3
    assert "dim" not in svg and "opacity" not in svg  # the other rows are not faded
    labels = [e.text for e in ET.fromstring(svg).iter(f"{{{NS['s']}}}text")]
    assert legend[0] in labels and legend[1] in labels  # identity is not color alone
    assert "Accent rows: separated (the interval excludes zero); other rows: not separated." in svg
    plain = report.interval_chart(
        [report.Row("a", 0.0, -0.1, 0.1)],
        title="t",
        subtitle="s",
        axis_label="x",
        domain=(-0.5, 0.5),
        legend=legend,
    )
    assert "ci em" not in plain and legend[0] not in plain
    wide = report.interval_chart(  # a legend wider than the figure flows onto a second line
        rows, title="t", subtitle="s", axis_label="x", domain=(-0.5, 0.5), legend=("x" * 100, "y")
    )
    keys = [e for e in ET.fromstring(wide).iter(f"{{{NS['s']}}}text") if e.text in ("y",)]
    assert keys and float(keys[0].get("x")) == report.LEFT + 24


def test_build_check_and_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    results = {
        "prereg": "prereg/0001-x.md",
        "sets": {
            "primary": {
                "level": 0.95,
                "entries": [
                    {"entry": "m1", "score": 0.6, "lo": 0.5, "hi": 0.7, "n_tasks": 10},
                    {"entry": "m2 [abcdefgh]", "score": 0.4, "lo": 0.3, "hi": 0.5, "n_tasks": 9},
                ],
            }
        },
    }
    board = tmp_path / "artifacts" / "e2" / "tb2"
    board.mkdir(parents=True)
    (board / "results.json").write_text(json.dumps(results))
    monkeypatch.setattr(report, "REPO", tmp_path)
    monkeypatch.setattr(report, "FIGURES", tmp_path / "docs" / "figures")
    assert report.main(["--check"]) == 1
    assert not (tmp_path / "docs").exists()  # --check writes nothing
    assert report.main([]) == 0
    skipped = (
        "skipped ['e1-shares.svg', 'e1-mde.svg', 'e2-epoch-swebench-scores.svg', "
        "'e2-tb2-gaps.svg', 'e2-tb2-gaps-compact.svg', 'e2-epoch-swebench-gaps.svg']"
    )  # the fixture has no adjacent pairs, so neither board gets a gap figure
    assert skipped in capsys.readouterr().out
    assert report.main(["--check"]) == 0
    assert "figures current" in capsys.readouterr().out
    manifest = json.loads((tmp_path / "docs" / "figures" / "manifest.json").read_text())
    assert list(manifest["figures"]) == ["e2-tb2-scores.svg"]
    assert "artifacts/e2/tb2/results.json" in manifest["figures"]["e2-tb2-scores.svg"]["sources"]
    svg = (tmp_path / "docs" / "figures" / "e2-tb2-scores.svg").read_text()
    assert "2 entries in rank order, 9 to 10 tasks" in svg and "m2 [abcd]" in svg
    assert "Source: artifacts/e2/tb2/results.json; analysis plan prereg/0001." in svg
    assert "analysis plan prereg/0001-x.md." in svg  # the full path stays in the description


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_check_writes_nothing_and_lists_each_stale_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    for board in ("tb2", "epoch-swebench"):  # the banked artifacts, copied
        dest = tmp_path / "artifacts" / "e2" / board
        dest.mkdir(parents=True)
        for name in ("results.json", "manifest.json"):
            shutil.copy(REPO / "artifacts" / "e2" / board / name, dest / name)
    figures = tmp_path / "docs" / "figures"
    shutil.copytree(BANKED, figures)
    reports = tmp_path / "docs" / "leaderboards"
    shutil.copytree(REPO / "docs" / "leaderboards", reports)
    monkeypatch.setattr(report, "REPO", tmp_path)
    monkeypatch.setattr(report, "FIGURES", figures)
    assert report.main(["--check"]) == 0
    capsys.readouterr()
    (figures / "e2-tb2-gaps.svg").write_text("<svg/>")
    (figures / "e2-tb2-scores.svg").unlink()
    (figures / "old.svg").write_text("<svg/>")
    (figures / "e1-shares.svg").write_text("<svg/>")  # no E1 artifact here, so the build skips it
    (figures / "manifest.json").write_text("{}")
    (reports / "tb2.md").write_text("# edited by hand\n")
    (reports / "epoch-swebench.md").unlink()
    (reports / "gone.md").write_text("# a board with no banked results\n")
    before = snapshot(tmp_path)
    assert report.main(["--check"]) == 1
    assert snapshot(tmp_path) == before  # nothing written, nothing touched
    out = capsys.readouterr().out
    for line in (
        "report: stale docs/figures/e2-tb2-gaps.svg: differs from what the artifacts give now",
        "report: stale docs/figures/e2-tb2-scores.svg: missing",
        "report: stale docs/figures/e1-shares.svg: its artifact is missing, so the build skips it",
        "report: stale docs/figures/old.svg: no figure builder makes it",
        "report: stale docs/figures/manifest.json: differs from what the artifacts give now",
        "report: stale docs/leaderboards/tb2.md: differs from what the artifacts give now",
        "report: stale docs/leaderboards/epoch-swebench.md: missing",
        "report: stale docs/leaderboards/gone.md: no banked results make it",
        "report: STALE 8 outputs",
        "and delete any output that no banked artifact makes",
    ):
        assert line in out
    (figures / "manifest.json").unlink()
    assert report.main(["--check"]) == 1
    assert "docs/figures/manifest.json: missing" in capsys.readouterr().out


def test_banked_figures_are_current() -> None:
    assert report.main(["--check"]) == 0


def test_check_runs_as_a_module() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "noisefloor.report", "--check"],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "figures current; leaderboard reports current" in done.stdout


def write_e1(root: Path) -> None:
    e1 = root / "artifacts" / "e1"
    e1.mkdir(parents=True)
    comps = [
        {"name": "task", "share": 0.31, "share_lo": 0.22, "share_hi": 0.4},
        {"name": "residual", "share": 0.52, "share_lo": 0.45, "share_hi": 0.58},
        {"name": "model:task", "share": 0.08, "share_lo": 0.05, "share_hi": 0.12},
        {"name": "harness", "share": 0.01, "share_lo": None, "share_hi": None},
    ]
    (e1 / "variance_components.json").write_text(
        json.dumps(
            {
                "components": comps,
                "n_runs": 1440,
                "prereg": "prereg/0004-x.md",
                "settings": {"level": 0.95},
            }
        )
    )
    rows = [
        {
            "tasks": t,
            "runs": k,
            "mde": 0.5 / (t * k) ** 0.5,
            "lo": 0.4 / (t * k) ** 0.5,
            "hi": 0.6 / (t * k) ** 0.5,
        }
        for t in (20, 40, 89, 200, 500)
        for k in (1, 3, 5)
    ]
    (e1 / "mde.json").write_text(json.dumps({"rows": rows, "prereg": "prereg/0004-x.md"}))


def test_e1_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "REPO", tmp_path)
    assert report.e1_shares() is None and report.e1_mde() is None
    write_e1(tmp_path)
    shares, sources = report.e1_shares()
    root = ET.fromstring(shares)
    labels = [e.text for e in root.findall("s:text", NS) if e.get("class") == "label"]
    assert labels == ["residual (logistic)", "task", "model x task", "harness"]
    assert "52.0% [45.0%, 58.0%]" in shares and "1.0%" in shares
    assert "synthetic mock tasks" in shares and "analysis plan prereg/0004." in shares
    assert sources == [tmp_path / "artifacts" / "e1" / "variance_components.json"]
    mde, _ = report.e1_mde()
    root = ET.fromstring(mde)
    assert len(root.findall("s:polyline", NS)) == 3
    assert len(root.findall("s:circle", NS)) == 15
    assert "5 runs per task" in mde and "1 run per task" in mde
    assert "Source: artifacts/e1/mde.json; analysis plan prereg/0004." in mde
    assert report.svg_height(mde) > 380  # the footer adds its line under the chart
    path = tmp_path / "artifacts" / "e1" / "variance_components.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"amendment": "prereg/0005-y.md"}))
    amended, _ = report.e1_shares()
    assert (
        "Source: artifacts/e1/variance_components.json; analysis plan prereg/0004, amended by "
        "prereg/0005.</text>" in amended
    )
    desc = ET.fromstring(amended).find("s:desc", NS).text
    assert "analysis plan prereg/0004-x.md, amended by prereg/0005-y.md." in desc
    with pytest.raises(ValueError, match="one to three"):
        report.line_chart(
            [], title="", subtitle="", x_label="", y_label="", x_ticks=[1, 2], y_domain=(0, 1)
        )


def test_line_chart_end_labels() -> None:
    apart = [
        report.Series("a", [(1, 0.9, None, None), (10, 0.8, None, None)]),
        report.Series("b", [(1, 0.2, None, None), (10, 0.1, None, None)]),
    ]
    close = [
        report.Series("a", [(1, 0.9, None, None), (10, 0.11, None, None)]),
        report.Series("b", [(1, 0.2, None, None), (10, 0.1, None, None)]),
    ]
    kw = {
        "title": "t",
        "subtitle": "s",
        "x_label": "x",
        "y_label": "y",
        "x_ticks": [1, 10],
        "y_domain": (0.0, 1.0),
    }

    def labels(svg: str) -> list:
        return [
            e.text for e in ET.fromstring(svg).findall("s:text", NS) if e.get("class") == "label"
        ]

    assert labels(report.line_chart(apart, **kw)) == ["a", "b", "a", "b"]  # legend + ends
    assert labels(report.line_chart(close, **kw)) == ["a", "b"]  # legend only
    assert report.svg_height(report.line_chart(close, **kw)) == 380


def gap_results(pairs: list[dict], **extra: str) -> dict:
    """A synthetic results.json with adjacent pairs only (mock data)."""
    return {
        "prereg": "prereg/0001-x.md",
        **extra,
        "sets": {"primary": {"level": 0.95, "q1": {"pairs": pairs}}},
    }


def pair(diff: float, lo: float, hi: float, higher: str = "a", lower: str = "b") -> dict:
    return {
        "higher": higher,
        "lower": lower,
        "difference": diff,
        "lo": lo,
        "hi": hi,
        "supported": lo > 0,
    }


def write_board(root: Path, board: str, results: dict) -> None:
    path = root / "artifacts" / "e2" / board
    path.mkdir(parents=True, exist_ok=True)
    (path / "results.json").write_text(json.dumps(results))


def test_gap_figure_marks_the_separated_pairs(tmp_path, monkeypatch) -> None:
    pairs = [pair(0.0001, -0.05, 0.05), pair(0.08, 0.02, 0.14)]
    write_board(tmp_path, "x", gap_results(pairs))
    monkeypatch.setattr(report, "REPO", tmp_path)
    made = report.e2_gaps("x")
    assert made is not None
    svg, _sources = made
    assert ET.fromstring(svg).find("s:title", NS).text == (
        "x: 1 of 2 adjacent pairs is statistically separated"
    )
    assert "+0.080 separated" in svg
    assert ">0.000<" in svg  # a gap that rounds to zero carries no sign
    lines = classes(svg, "line")
    assert lines.count("zero") == 1 and lines.count("ci em") == 2 and lines.count("ci") == 2
    assert "separated (the interval excludes zero)" in svg
    assert "Source: artifacts/e2/x/results.json; analysis plan prereg/0001." in svg
    assert "Separated pairs: #2 vs #3." in ET.fromstring(svg).find("s:desc", NS).text
    compact, _ = report.e2_gaps_compact("x")
    assert "Separated pairs: #2 vs #3." in ET.fromstring(compact).find("s:desc", NS).text
    write_board(tmp_path, "y", gap_results([pair(0.01, -0.02, 0.04), pair(0.0, 0.0, 0.0)]))
    title = ET.fromstring(report.e2_gaps("y")[0]).find("s:title", NS).text
    assert title.endswith("0 of 2 adjacent pairs are statistically separated")
    assert "ci em" not in report.e2_gaps("y")[0]  # nothing to accent
    assert "No adjacent pair is separated." in report.e2_gaps("y")[0]
    compact = report.e2_gaps_compact("y")[0]
    assert "ci em" not in compact and "Accent rows" not in compact  # no accent, so no legend
    assert compact_labels(compact) == ["#1 vs #2"]
    write_board(tmp_path, "z", gap_results([]))
    assert report.e2_gaps("z") is None and report.e2_gaps_compact("z") is None
    assert report.e2_gaps("missing") is None and report.e2_gaps_compact("missing") is None


def test_gap_rows_name_the_higher_entry_and_both_ranks(tmp_path, monkeypatch) -> None:
    long = "Agent__" + "x" * 80
    pairs = [
        pair(0.01, -0.02, 0.04, "alpha", "beta"),
        pair(0.02, -0.01, 0.05, "beta", long),
        pair(0.08, 0.02, 0.14, long, "gamma [abcdefgh]"),
        pair(0.01, -0.02, 0.04, "gamma [abcdefgh]", "delta"),
    ]
    write_board(tmp_path, "x", gap_results(pairs))
    monkeypatch.setattr(report, "REPO", tmp_path)
    svg, _ = report.e2_gaps("x")
    root = ET.fromstring(svg)
    labels = [e.text for e in root.iter(f"{{{NS['s']}}}text") if (e.text or "").startswith("#")]
    assert labels[:2] == ["#1 alpha vs #2", "#2 beta vs #3"]
    assert labels[2].startswith("#3 Agent__xxx") and labels[2].endswith("… vs #4")  # name cut
    assert labels[3] == "#4 gamma [abcd] vs #5"  # a long run id is shortened, as elsewhere
    room = report.GAP_LABEL_WIDTH - report.LEFT
    assert all(report.text_px(t, report.FONTS["label"][0]) <= room for t in labels)


ROUNDING = 0.11  # positions in the SVG are written to 0.1 px


def compact_labels(svg: str) -> list[str]:
    """The first lines of a compact figure's labels, top down, after checking how each sits.

    Labels keep BLOCK_PITCH between first baselines and stay beside the plot (a first line at
    most centered on its top edge, a last baseline at most on its bottom edge). Each label's
    numbers sit BLOCK_LINE under its first line, and its leader line runs from just past the end
    of its row's interval along the row, then to the middle of the label's first line, which
    lies at most BLOCK_SHIFT off the row.
    """
    root = list(ET.fromstring(svg))

    def of(tag: str, *names: str) -> list[ET.Element]:
        return [e for e in root if e.tag == f"{{{NS['s']}}}{tag}" and e.get("class") in names]

    grid_top = min(float(e.get("y1")) for e in of("line", "grid"))
    top, bottom = grid_top + 4, float(of("line", "axis")[0].get("y1"))
    middles = sorted(float(e.get("cy")) for e in of("circle", "dot", "dot em"))
    middles = [m for m in middles if m > grid_top]  # the legend keys sit above the plot
    ends = {e.get("y1"): float(e.get("x2")) for e in of("line", "ci", "ci em")}
    firsts, notes = of("text", "label", "label em"), of("text", "note")
    leaders = of("polyline", "leader")
    baselines = []
    for first, note, leader in zip(firsts, notes, leaders, strict=True):
        row = int((first.text or "").split()[0][1:]) - 1  # "#63 vs #64 ..." labels row 62
        b, x = float(first.get("y")), float(first.get("x"))
        assert float(note.get("x")) == x
        assert abs(float(note.get("y")) - (b + report.BLOCK_LINE)) <= ROUNDING
        points = [p.split(",") for p in leader.get("points").split()]
        (sx, sy), (_, ey), (tx, ty) = ([float(v) for v in p] for p in points)
        assert sy == ey == middles[row] and sx > ends[points[0][1]]  # along its row, past its end
        assert abs(tx - (x - 5)) <= ROUNDING and abs(ty - (b - report.TEXT_MID)) <= ROUNDING
        assert abs(b - (middles[row] + report.TEXT_MID)) <= report.BLOCK_SHIFT + ROUNDING
        assert b >= top + report.TEXT_MID - ROUNDING
        assert float(note.get("y")) <= bottom + ROUNDING
        baselines.append(b)
    assert all(b - a >= report.BLOCK_PITCH - ROUNDING for a, b in itertools.pairwise(baselines))
    return [e.text or "" for e in firsts]


def test_spread_keeps_order_and_spacing() -> None:
    assert report.spread([], 15.0) == []
    assert report.spread([0.0, 30.0], 15.0) == [0.0, 30.0]  # far enough apart: unchanged
    assert report.spread([0.0, 12.0], 15.0) == [-1.5, 13.5]  # both move, by the same amount
    assert report.spread([0.0, 12.0, 24.0, 48.0], 15.0) == [-3.0, 12.0, 27.0, 48.0]
    # Bounds hold the first position at or above lo and the last at or below hi.
    assert report.spread([0.0, 12.0], 15.0, lo=0.0) == [0.0, 15.0]
    assert report.spread([0.0, 12.0], 15.0, hi=12.0) == [-3.0, 12.0]
    assert report.spread([5.0], 15.0, lo=0.0, hi=4.0) == [4.0]
    with pytest.raises(ValueError, match="do not fit"):
        report.spread([0.0, 1.0, 2.0], 15.0, lo=0.0, hi=29.0)


def nearest(ys: np.ndarray, pitch: float, lo: float, hi: float) -> float:
    """The least squared distance from ``ys`` to positions ``pitch`` apart in [lo, hi] (SLSQP)."""
    cons = [{"type": "ineq", "fun": lambda p: np.array([p[0] - lo, hi - p[-1]])}]
    if len(ys) > 1:
        cons.append({"type": "ineq", "fun": lambda p: np.diff(p) - pitch})
    start = lo + pitch * np.arange(len(ys))
    found = minimize(
        lambda p: float(np.sum((p - ys) ** 2)), start, method="SLSQP", constraints=cons
    )
    assert found.success
    return float(found.fun)


def test_bounded_spread_is_nearest() -> None:
    rng = np.random.default_rng(20261223)
    for _ in range(25):
        n = int(rng.integers(1, 6))
        ys = np.sort(rng.uniform(0.0, 100.0, n))
        pitch, lo = float(rng.uniform(5.0, 30.0)), float(rng.uniform(-20.0, 60.0))
        hi = lo + (n - 1) * pitch + float(rng.uniform(0.0, 60.0))
        got = np.array(report.spread(list(ys), pitch, lo, hi))
        assert np.all(np.diff(got) >= pitch - 1e-9) and lo - 1e-9 <= got[0] and got[-1] <= hi + 1e-9
        assert float(np.sum((got - ys) ** 2)) <= nearest(ys, pitch, lo, hi) + 1e-6


def test_place_blocks_rules() -> None:
    mid = report.TEXT_MID
    # Rows far apart: each label's first line is centered on its row.
    assert report._place_blocks([(0, 10.0), (9, 100.0)], 0.0, 200.0) == {0: 10 + mid, 9: 100 + mid}
    # A row closer than ROW_GAP to a labeled row is left out.
    assert report._place_blocks([(0, 10.0), (1, 13.0)], 0.0, 200.0) == {0: 10 + mid}
    # Labels move apart to BLOCK_PITCH inside the bounds; a full column takes no more.
    placed = report._place_blocks([(0, 10.0), (5, 30.0), (9, 45.0)], 0.0, 50.0)
    assert placed == {0: 6.5, 5: 6.5 + report.BLOCK_PITCH}
    # Rows 5 px apart: a sixth label would move the first more than BLOCK_SHIFT off its row.
    crowded = report._place_blocks([(k, 10.0 + 5 * k) for k in range(8)], -1e3, 1e3)
    assert list(crowded) == [0, 1, 2, 3, 4]


def test_compact_labels_join_their_rows_and_never_collide(tmp_path, monkeypatch) -> None:
    pairs = [pair(0.01, -0.03, 0.05) for _ in range(12)]
    for i in (2, 4, 6, 8):
        pairs[i] = pair(0.05, 0.01, 0.09)  # separated rows, two rows apart
    write_board(tmp_path, "close", gap_results(pairs))
    monkeypatch.setattr(report, "REPO", tmp_path)
    svg, _ = report.e2_gaps_compact("close")
    # Rows grow until the column beside the plot holds a label for the top pair and for every
    # separated pair; each label joins its row by a leader line, and none collide.
    assert compact_labels(svg) == [
        "#1 vs #2",
        "#3 vs #4 separated",
        "#5 vs #6 separated",
        "#7 vs #8 separated",
        "#9 vs #10 separated",
    ]
    assert classes(svg, "circle").count("dot em") == 4 + 1  # every separated row, and the key


def test_compact_labels_that_do_not_fit_are_left_out(tmp_path, monkeypatch) -> None:
    pairs = [pair(0.01, -0.03, 0.05) for _ in range(60)]
    for i in range(40, 52):
        pairs[i] = pair(0.05, 0.01, 0.09)  # twelve separated rows in a run
    write_board(tmp_path, "run", gap_results(pairs))
    monkeypatch.setattr(report, "REPO", tmp_path)
    svg, _ = report.e2_gaps_compact("run")
    # Five labels of the run fit within BLOCK_SHIFT of their rows; the other seven are left out,
    # and every separated row keeps the accent color.
    run = [f"#{k} vs #{k + 1} separated" for k in range(41, 46)]
    assert compact_labels(svg) == ["#1 vs #2", *run]
    assert classes(svg, "circle").count("dot em") == 12 + 1


DARK = re.compile(r"@media \(prefers-color-scheme: dark\) \{(.*?)\n\}", re.S)


def palette(mode: str, style: str = report.STYLE) -> dict[str, str]:
    """The colors a figure style gives its custom properties in one color scheme."""
    text = DARK.sub("", style) if mode == "light" else "".join(DARK.findall(style))
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", text))


def contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two #rrggbb colors."""

    def luminance(color: str) -> float:
        def linear(c: int) -> float:
            s = c / 255
            return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
        return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)

    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize(("mode", "page"), [("light", "#ffffff"), ("dark", "#0d1117")])
def test_marks_and_text_clear_contrast_in_both_modes(mode: str, page: str) -> None:
    colors = palette(mode)
    assert set(colors) >= {"surface", "ink", "ink2", "muted", "s1", "s2"}
    # Every interval and dot of the score and gap figures, accented or not, clears 3:1 against
    # the figure's own surface and against GitHub's page in that scheme (#0d1117 is its dark
    # page). The third slot is drawn only in E1's line chart, whose lines are named in text.
    for mark in ("s1", "s2"):
        for background in (colors["surface"], page):
            assert contrast(colors[mark], background) >= 3.0, (mode, mark, background)
    for ink in ("ink", "ink2", "muted"):  # titles, labels, notes, ticks, and axis titles
        assert contrast(colors[ink], colors["surface"]) >= 4.5, (mode, ink)
    assert "opacity" not in report.STYLE  # no mark is drawn faded


@pytest.mark.parametrize(("mode", "page"), [("light", "#ffffff"), ("dark", "#0d1117")])
def test_compact_marks_and_text_clear_contrast_in_both_modes(mode: str, page: str) -> None:
    colors = palette(mode, report.COMPACT_STYLE)
    assert {k: v for k, v in colors.items() if k != "quiet"} == palette(mode)  # shared palette
    # Rows that are not separated wear a neutral (a gray: red, green, and blue within 10 of each
    # other), not a categorical hue; separated rows wear the accent. Both, and the muted ink of
    # the leader lines, clear 3:1 against the figure's surface and GitHub's page.
    red, green, blue = (int(colors["quiet"][i : i + 2], 16) for i in (1, 3, 5))
    assert max(red, green, blue) - min(red, green, blue) <= 10
    assert re.search(r"\.ci \{ stroke: var\(--quiet\);", report.COMPACT_STYLE)
    assert re.search(r"\.ci\.em \{ stroke: var\(--s2\);", report.COMPACT_STYLE)
    for mark in ("quiet", "s2", "muted"):
        for background in (colors["surface"], page):
            assert contrast(colors[mark], background) >= 3.0, (mode, mark, background)
    for ink in ("ink", "ink2", "muted"):
        assert contrast(colors[ink], colors["surface"]) >= 4.5, (mode, ink)
    assert "opacity" not in report.COMPACT_STYLE


@pytest.mark.parametrize(("mode", "page"), [("light", "#ffffff"), ("dark", "#0d1117")])
def test_full_gap_figures_match_the_compact_encoding(mode: str, page: str) -> None:
    colors = palette(mode, report.GAPS_STYLE)
    # The full gaps figures keep the shared palette and take the compact figure's neutral ink
    # for rows that are not separated, so a reader who clicks through sees the same encoding.
    assert {k: v for k, v in colors.items() if k != "quiet"} == palette(mode)
    assert colors["quiet"] == palette(mode, report.COMPACT_STYLE)["quiet"]
    assert re.search(r"\.ci \{ stroke: var\(--quiet\); \}", report.GAPS_STYLE)
    assert re.search(r"\.ci\.em \{ stroke: var\(--s2\); stroke-width: 3; \}", report.GAPS_STYLE)
    for mark in ("quiet", "s2"):
        for background in (colors["surface"], page):
            assert contrast(colors[mark], background) >= 3.0, (mode, mark, background)
    assert "opacity" not in report.GAPS_STYLE
    for name in ("e2-tb2-gaps.svg", "e2-epoch-swebench-gaps.svg"):
        text = (BANKED / name).read_text()
        assert "--quiet" in text, name
        assert "neutral gray rows: not separated" in text, name


def test_banked_figures_use_american_spelling() -> None:
    texts = {p.name: p.read_text() for p in sorted(BANKED.glob("*.svg"))}
    assert all("neighbour" not in text for text in texts.values())
    assert "gap between neighboring entries" in texts["e2-tb2-gaps.svg"]
    assert "gap between neighboring entries" in texts["e2-tb2-gaps-compact.svg"]


def test_compact_gap_figure_keeps_its_height_limit(tmp_path, monkeypatch) -> None:
    pairs = [pair(0.01, -0.03, 0.05) for _ in range(300)]
    pairs[0] = pair(0.02, 0.01, 0.03)  # the top pair, separated
    pairs[5] = pair(0.05, 0.01, 0.09)  # about 5 px below the top row once rows shrink
    pairs[40] = pair(0.05, 0.01, 0.09)
    pairs[41] = pair(0.05, 0.02, 0.08)  # too close to the row above to carry a label
    write_board(tmp_path, "big", gap_results(pairs))
    monkeypatch.setattr(report, "REPO", tmp_path)
    svg, _ = report.e2_gaps_compact("big")
    assert report.svg_height(svg) <= report.COMPACT_HEIGHT
    # Labels never collide, and each joins its own row by a leader line; a row closer than
    # ROW_GAP to a labeled row goes unlabeled.
    assert compact_labels(svg) == [
        "#1 vs #2 separated",
        "#6 vs #7 separated",
        "#41 vs #42 separated",
    ]
    assert classes(svg, "line").count("ci em") == 4 + 1  # four separated rows and the legend key
    few = [pair(0.01, -0.03, 0.05), pair(0.05, 0.01, 0.09), pair(0.05, 0.02, 0.08)]
    write_board(tmp_path, "few", gap_results(few))
    svg, _ = report.e2_gaps_compact("few")
    # Few pairs: the rows grow so that the top pair and both separated pairs get a label.
    assert compact_labels(svg) == ["#1 vs #2", "#2 vs #3 separated", "#3 vs #4 separated"]
    assert report.svg_height(svg) <= report.COMPACT_HEIGHT


def test_plan_names_its_amendment() -> None:
    assert report._plan({"prereg": "prereg/0001-a.md"}) == ("prereg/0001", "prereg/0001-a.md")
    assert report._plan({"prereg": "p", "amendment": "prereg/0002-b.md"}) == (
        "p, amended by prereg/0002",
        "p, amended by prereg/0002-b.md",
    )
    assert report._rel(Path("/elsewhere/x.json")) == "/elsewhere/x.json"


def results_of(board: str) -> dict:
    return json.loads((REPO / "artifacts" / "e2" / board / "results.json").read_text())


@pytest.mark.parametrize(
    ("name", "board"),
    [
        ("e2-tb2-gaps.svg", "tb2"),
        ("e2-tb2-gaps-compact.svg", "tb2"),
        ("e2-epoch-swebench-gaps.svg", "epoch-swebench"),
    ],
)
def test_banked_gap_figures_count_what_the_results_say(name: str, board: str) -> None:
    svg = (BANKED / name).read_text()
    q1 = results_of(board)["sets"]["primary"]["q1"]
    title = ET.fromstring(svg).find("s:title", NS).text
    match = re.search(r"(\d+) of (\d+) adjacent pairs", title)
    assert match is not None
    assert (int(match[1]), int(match[2])) == (q1["n_supported"], q1["n_pairs"])
    assert q1["n_pairs"] == len(q1["pairs"])
    accents = sum(1 for c in classes(svg, "circle") if "em" in c.split())
    assert accents == q1["n_supported"] + 1  # the separated rows and the legend key
    assert classes(svg, "line").count("zero") == 1


def test_banked_compact_figure_is_short_reads_on_a_phone_and_labels_few_rows() -> None:
    svg = (BANKED / "e2-tb2-gaps-compact.svg").read_text()
    root = ET.fromstring(svg)
    width = int(root.get("width"))
    assert report.svg_height(svg) <= report.COMPACT_HEIGHT < 1144
    # Narrow enough to read on a phone (the limit was GitHub's 830 px README column until the
    # figure was narrowed for phones): in a 390 px viewport GitHub draws the README column 324 px
    # wide, so the figure shows at 324 / width of its size and its smallest text at 10 px or more.
    assert width <= 560
    font = style_fonts(style_of(svg))
    smallest = min(font(e.get("class") or "")[0] for e in root.iter(f"{{{NS['s']}}}text"))
    assert smallest * 324 / width >= 10
    q1 = results_of("tb2")["sets"]["primary"]["q1"]
    expected = [
        f"#{i + 1} vs #{i + 2}" + (" separated" if p["supported"] else "")
        for i, p in enumerate(q1["pairs"])
        if i == 0 or p["supported"]
    ]
    assert compact_labels(svg) == expected  # the top pair and every separated pair
    # The description names the colors the legend shows.
    first, second = report.GAP_LEGEND
    legend = f"Accent rows, drawn heavier: {first}; neutral gray rows: {second}."
    assert legend in root.find("s:desc", NS).text


@pytest.mark.parametrize("name", ["e2-epoch-swebench-scores.svg", "e2-epoch-swebench-gaps.svg"])
def test_epoch_captions_name_the_amendment(name: str) -> None:
    svg = (BANKED / name).read_text()
    root = ET.fromstring(svg)
    feet = [e.text for e in root.iter(f"{{{NS['s']}}}text") if e.get("class") == "foot"]
    assert any("analysis plan prereg/0001, amended by prereg/0002." in f for f in feet)
    assert "amended by prereg/0002-e2-amend-epoch-reference-rule.md" in root.find("s:desc", NS).text


RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")


def style_of(svg: str) -> str:
    """The text of an SVG's style block."""
    return "".join(ET.fromstring(svg).find("s:style", NS).itertext())


def style_fonts(style: str) -> Callable[[str], tuple[float, bool]]:
    """Font size and boldness (weight 600 or more) of a text class under a figure style."""
    rules = [(sel.strip(), decls) for sel, decls in RULE.findall(style)]

    def font(names: str) -> tuple[float, bool]:
        size, weight = None, 400
        for sel, decls in rules:  # in order, so a later or compound rule overrides
            if sel.startswith(".") and set(sel[1:].split(".")) <= set(names.split()):
                if found := re.search(r"font-size:\s*([\d.]+)px", decls):
                    size = float(found[1])
                if found := re.search(r"font-weight:\s*(\d+)", decls):
                    weight = int(found[1])
        assert size is not None, names
        return size, weight >= 600

    return font


@pytest.mark.parametrize(
    ("style", "fonts"),
    [(report.STYLE, report.FONTS), (report.COMPACT_STYLE, report.COMPACT_FONTS)],
    ids=["figures", "compact"],
)
def test_layout_fonts_match_the_styles(style: str, fonts: dict[str, tuple[float, bool]]) -> None:
    font = style_fonts(style)  # what browsers draw, which layout estimates must agree with
    assert {names: font(names) for names in fonts} == fonts


def right_edges(svg: str) -> list[tuple[float, str]]:
    """Each text's estimated right edge (rotated text, which runs vertically, is left out)."""
    edges = []
    font = style_fonts(style_of(svg))
    for e in ET.fromstring(svg).iter(f"{{{NS['s']}}}text"):
        if e.get("transform"):
            continue
        size, bold = font(e.get("class") or "")
        width = report.text_px(e.text or "", size, bold=bold)
        anchor = e.get("text-anchor", "start")
        x = float(e.get("x"))
        edges.append((x + {"start": width, "middle": width / 2, "end": 0.0}[anchor], e.text or ""))
    return edges


def test_no_text_comes_near_the_right_edge(tmp_path, monkeypatch) -> None:
    svgs = {p.name: p.read_text() for p in sorted(BANKED.glob("*.svg"))}
    monkeypatch.setattr(report, "REPO", tmp_path)
    write_e1(tmp_path)
    svgs["e1-shares"] = report.e1_shares()[0]
    svgs["e1-mde"] = report.e1_mde()[0]
    assert len(svgs) >= 7
    for name, svg in svgs.items():
        limit = int(ET.fromstring(svg).get("width")) - report.RIGHT_MARGIN
        for edge, text in right_edges(svg):
            assert edge <= limit, f"{name}: {text!r} reaches {edge:.0f} > {limit}"


def test_compact_labels_stop_short_of_the_margin_by_more_than_float_noise() -> None:
    # The compact figure's label column is set against the margin, and a label with two-digit
    # ranks and "separated" (179.4 px by text_px) would end exactly on it. Whether it then passes
    # test_no_text_comes_near_the_right_edge turns on the last bit of text_px's sum, which
    # Python 3.11 and 3.12 round differently. So the labels keep more room than float noise:
    # 1e-9 px is far above that noise and far below the 0.1 px steps the SVG writes.
    svg = (BANKED / "e2-tb2-gaps-compact.svg").read_text()
    root = ET.fromstring(svg)
    limit = int(root.get("width")) - report.RIGHT_MARGIN
    font = style_fonts(style_of(svg))
    column = [
        e
        for e in root.iter(f"{{{NS['s']}}}text")
        if e.get("class") in ("label", "label em", "note")
    ]
    assert len(column) == 2 * len(compact_labels(svg))  # each label's ranks and numbers
    for e in column:
        size, bold = font(e.get("class") or "")
        end = float(e.get("x")) + report.text_px(e.text or "", size, bold=bold)
        assert end < limit - 1e-9, (e.text, end)
