"""Figures for README.md and docs/REPORT.md, generated from banked artifacts (``make report``).

``python -m noisefloor.report`` writes static SVG figures into ``docs/figures/`` and a
``manifest.json`` with the SHA-256 of every artifact each figure was drawn from. ``--check``
writes nothing: it lists every stale output and exits 1 if there is one. A stale output is a
figure or the manifest that is missing or differs from what the artifacts give now, an SVG in
``docs/figures/`` that no builder makes, or a leaderboard confidence report in
``docs/leaderboards/`` that differs from what ``python -m noisefloor.reanalysis report`` makes
of its banked artifacts.

Figures carry their own light and dark colors (CSS custom properties with a
``prefers-color-scheme`` query) and an SVG title and description for screen readers. A
figure whose artifact does not exist yet is skipped and listed as skipped. A gap figure's title
states its takeaway, computed from the artifact; zero gets its own reference line whenever the
axis spans it; and text is placed by a conservative width estimate (``text_px``), wrapping where
needed, so that none comes within ``RIGHT_MARGIN`` pixels of the right edge.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from noisefloor.reanalysis import report as leaderboards

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "docs" / "figures"
BOARDS = {"tb2": "Terminal-Bench 2.0", "epoch-swebench": "SWE-bench Verified (Epoch AI)"}
LEFT = 16  # x of left-aligned text
RIGHT_MARGIN = 10  # no text comes closer than this to a figure's right edge (pixels)
COMPACT_HEIGHT = 540  # height limit of the compact gaps figure for README's first screen
# Width of the compact gaps figure. On a 390 px phone, GitHub draws the README column 324 px
# wide (the page and the file box leave 33 px on each side, measured in a first-visit audit),
# so the figure shows at 324 / 420 of its size and its smallest text (13 px) at 10 px.
COMPACT_WIDTH = 420

# Reference palette roles (light, dark): chart surface, inks, hairlines, and series slots. The
# rest of this comment describes STYLE, the style every figure but the compact gaps figure
# shares (COMPACT_STYLE is described below). The accent (slot 2) marks emphasized rows and every
# other row keeps slot 1 at full strength, so that all intervals and dots clear 3:1 against the
# surface (and against GitHub's light and dark pages) in both schemes; nothing is drawn faded.
# Text wears the inks, each at least 4.5:1; ticks and axis titles take the reference secondary
# inks. The zero line wears ink2, 1.5 px.
PALETTE = """
svg { --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #666666;
  --grid: #e1e0d9; --axis: #c3c2b7; --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; }
@media (prefers-color-scheme: dark) {
  svg { --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #9c9c9c;
    --grid: #2c2c2a; --axis: #383835; --s1: #3987e5; --s2: #d95926; --s3: #199e70; }
}
""".strip()
STYLE = (
    PALETTE
    + "\n"
    + """
text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.bg { fill: var(--surface); }
.title { fill: var(--ink); font-size: 15px; font-weight: 600; }
.sub { fill: var(--ink2); font-size: 12px; }
.label { fill: var(--ink2); font-size: 11px; }
.note { fill: var(--ink2); font-size: 11px; font-variant-numeric: tabular-nums; }
.tick { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.foot { fill: var(--ink2); font-size: 11px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.zero { stroke: var(--ink2); stroke-width: 1.5; }
.ci { stroke: var(--s1); stroke-width: 2; stroke-linecap: round; }
.dot { fill: var(--s1); stroke: var(--surface); stroke-width: 2; }
.ci.em { stroke: var(--s2); } .dot.em { fill: var(--s2); }
.dot.sm { stroke-width: 1; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.c1 { stroke: var(--s1); } .c2 { stroke: var(--s2); } .c3 { stroke: var(--s3); }
.f1 { fill: var(--s1); } .f2 { fill: var(--s2); } .f3 { fill: var(--s3); }
.ring { stroke: var(--surface); stroke-width: 2; }
""".strip()
)
# The full gaps figures share STYLE but draw rows that are not separated in the neutral ink of
# COMPACT_STYLE, --quiet, and separated rows with heavier accent lines, so that they read the
# same way as the compact figure that links to them. --quiet clears 3:1 against the surface and
# GitHub's page in both schemes.
GAPS_STYLE = (
    STYLE
    + "\n"
    + """
svg { --quiet: #8f8d87; }
@media (prefers-color-scheme: dark) {
  svg { --quiet: #6c6b67; }
}
.ci { stroke: var(--quiet); } .dot { fill: var(--quiet); }
.ci.em { stroke: var(--s2); stroke-width: 3; } .dot.em { fill: var(--s2); }
""".strip()
)

# Size in pixels and boldness of each text class in STYLE, for the width estimate.
FONTS: dict[str, tuple[float, bool]] = {
    "title": (15.0, True),
    "sub": (12.0, False),
    "label": (11.0, False),
    "note": (11.0, False),
    "tick": (11.0, False),
    "foot": (11.0, False),
}

# Advance widths in em, rounded up from DejaVu Sans, one of the widest fonts that system-ui
# resolves to; its bold face is at most 15% wider. A character not listed counts as 1 em.
_WIDTH_CLASSES = (
    ("ijl'", 0.30),
    ("IJ|.,:;/ ", 0.40),
    ('frt!()[]{}-"', 0.46),
    ("_", 0.52),
    ("cksvxyz", 0.60),
    ("abdeghnopqu0123456789$?", 0.64),
    ("ABEFKLPRSTVXYZ", 0.70),
    ("CDGHNOQU&", 0.79),
    ("w+=<>~^#*", 0.84),
    ("mMW%@", 1.0),
)
_EM = {ch: em for chars, em in _WIDTH_CLASSES for ch in chars}


def text_px(text: str, size: float, *, bold: bool = False) -> float:
    """An upper estimate of the rendered width of ``text`` at ``size`` pixels."""
    return sum(_EM.get(ch, 1.0) for ch in text) * size * (1.15 if bold else 1.0)


def wrap(text: str, max_px: float, size: float, *, bold: bool = False) -> list[str]:
    """Lines of ``text`` that each fit ``max_px`` by ``text_px``.

    A text that does not fit breaks after its first ``": "`` when the part before it fills at
    least a quarter of the line, then between words; two lines are balanced so that the second
    is not a stub. A single word wider than ``max_px`` stays whole on its own line.
    """

    def width(line: str) -> float:
        return text_px(line, size, bold=bold)

    if width(text) <= max_px:
        return [text]
    head, sep, tail = text.partition(": ")
    if sep and tail and max_px / 4 <= width(head + ":") <= max_px:
        return [head + ":", *wrap(tail, max_px, size, bold=bold)]
    words = text.split()
    lines: list[str] = []
    line = ""
    for word in words:
        candidate = f"{line} {word}" if line else word
        if line and width(candidate) > max_px:
            lines.append(line)
            line = word
        else:
            line = candidate
    lines.append(line)
    if len(lines) == 2:
        splits = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
        fitting = [pair for pair in splits if max(map(width, pair)) <= max_px]
        if fitting:
            lines = list(min(fitting, key=lambda pair: max(map(width, pair))))
    return lines


@dataclass(frozen=True)
class Row:
    """One labeled estimate with its interval (``lo``/``hi`` may be missing).

    ``emphasis`` marks a row for the accent color; the other rows keep the series color.
    ``label_shift`` moves the row's label and note down by that many pixels (up when
    negative), so that labels of nearby rows in a dense chart keep their distance.
    """

    label: str
    estimate: float
    lo: float | None
    hi: float | None
    note: str = ""
    emphasis: bool = False
    label_shift: float = 0.0


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _fit(text: str, width: float, size: float = 11.0) -> str:
    """Shorten a label to fit ``width`` pixels by ``text_px`` (an ellipsis marks the cut)."""
    if text_px(text, size) <= width:
        return text
    while text and text_px(text + "…", size) > width:
        text = text[:-1]
    return text + "…"


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values covering ``[lo, hi]`` (steps of 1, 2, or 5 times a power of 10)."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / count
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    ticks = []
    value = first
    while value <= hi + step * 1e-9:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _header(title: str, subtitle: str, width: int) -> tuple[list[str], float]:
    """SVG text for the title and subtitle, each wrapped to the figure, and the last baseline."""
    room = width - LEFT - RIGHT_MARGIN
    size, bold = FONTS["title"]
    out: list[str] = []
    y = 24.0
    for i, line in enumerate(wrap(title, room, size, bold=bold)):
        y += 19 if i else 0
        out.append(f'<text class="title" x="{LEFT}" y="{y:g}">{_esc(line)}</text>')
    for i, line in enumerate(wrap(subtitle, room, FONTS["sub"][0])):
        y += 16 if i else 18
        out.append(f'<text class="sub" x="{LEFT}" y="{y:g}">{_esc(line)}</text>')
    return out, y


def _footer(text: str, width: int, y: float) -> tuple[list[str], float]:
    """SVG text for a footer (wrapped to the figure) from baseline ``y``, and the last baseline."""
    out = []
    for i, line in enumerate(wrap(text, width - LEFT - RIGHT_MARGIN, FONTS["foot"][0])):
        y += 14 if i else 0
        out.append(f'<text class="foot" x="{LEFT}" y="{y:g}">{_esc(line)}</text>')
    return out, y


def _legend(
    entries: Sequence[tuple[str, str]], y: float, width: int, radius: float, small: str = ""
) -> tuple[list[str], float]:
    """A one-line legend of interval keys (``(class suffix, text)``) from baseline ``y``.

    Each key is a short interval with its dot beside the text, which stays in an ink color; a
    key's class suffix (``" em"``, or ``""`` for the series color) is the one its rows wear.
    An entry that would cross the right margin starts a new line.
    """
    out: list[str] = []
    x = float(LEFT)
    size = FONTS["label"][0]
    for cls, text in entries:
        needed = 24 + text_px(text, size)
        if x > LEFT and x + needed > width - RIGHT_MARGIN:
            x, y = float(LEFT), y + 16
        ky = y - 4
        out.append(
            f'<line class="ci{cls}" x1="{x:.1f}" y1="{ky:g}" x2="{x + 18:.1f}" y2="{ky:g}"/>'
        )
        out.append(f'<circle class="dot{cls}{small}" cx="{x + 9:.1f}" cy="{ky:g}" r="{radius:g}"/>')
        out.append(f'<text class="label" x="{x + 24:.1f}" y="{y:g}">{_esc(text)}</text>')
        x += needed + 20
    return out, y


def interval_chart(
    rows: Sequence[Row],
    *,
    title: str,
    subtitle: str,
    axis_label: str,
    domain: tuple[float, float],
    tick_format: Callable[[float], str] = lambda v: f"{v:g}",
    width: int = 760,
    row_height: float = 16,
    label_width: int = 260,
    legend: tuple[str, str] | None = None,
    footer: str = "",
    desc: str = "",
    dot_radius: float = 4.0,
    quiet_rest: bool = False,
) -> str:
    """A dot-and-interval chart: one row per estimate on a shared horizontal axis.

    Zero gets its own reference line (class ``zero``) whenever it lies strictly inside
    ``domain``. When any row has ``emphasis``, those rows take the accent color (class ``em``),
    the others keep the series color, and ``legend`` names the two groups. The note column
    is as wide as the longest note; a row's label and note move together by its
    ``label_shift``. ``footer`` is a line under the axis (the source), and ``desc`` extends the
    screen-reader description. With ``quiet_rest``, the rows that are not emphasized take the
    neutral ink of ``GAPS_STYLE`` instead of the series color.
    """
    lo_d, hi_d = domain
    if not hi_d > lo_d:
        raise ValueError("domain needs hi > lo")
    emphasized = any(r.emphasis for r in rows)
    ticks = nice_ticks(lo_d, hi_d)
    tick_text = [tick_format(t) for t in ticks]
    note_px = max((text_px(r.note, FONTS["note"][0]) for r in rows if r.note), default=0.0)
    tick_half = max(text_px(t, FONTS["tick"][0]) for t in tick_text) / 2
    x0 = label_width + 12
    x1 = width - RIGHT_MARGIN - max(12 + note_px if note_px else 0.0, tick_half)

    def x(v: float) -> float:
        return x0 + (min(max(v, lo_d), hi_d) - lo_d) / (hi_d - lo_d) * (x1 - x0)

    small = " sm" if dot_radius < 4 else ""
    head, y = _header(title, subtitle, width)
    keys: list[str] = []
    if emphasized and legend:
        entries = list(zip((" em", ""), legend, strict=True))
        keys, y = _legend(entries, y + 20, width, dot_radius, small)
    top = y + 16
    plot_bottom = top + row_height * len(rows)
    # The axis title's baseline is 34 px under the plot; a footer starts 20 px under that.
    foot, last = _footer(footer, width, plot_bottom + 54) if footer else ([], plot_bottom + 34)
    height = math.ceil(last + 12)
    rest = "neutral gray rows" if quiet_rest else "other rows"
    accent = "Accent rows, drawn heavier" if quiet_rest else "Accent rows"
    groups = f" {accent}: {legend[0]}; {rest}: {legend[1]}." if emphasized and legend else ""
    description = (
        f"{subtitle}{groups} One row per item; the dot is the estimate and the line its interval."
        + (f" {desc}" if desc else "")
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
        f'<title id="t">{_esc(title)}</title>',
        f'<desc id="d">{_esc(description)}</desc>',
        f"<style>{GAPS_STYLE if quiet_rest else STYLE}</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}"/>',
        *head,
        *keys,
    ]
    spans_zero = lo_d < 0.0 < hi_d
    for tick, text in zip(ticks, tick_text, strict=True):
        tx = x(tick)
        if not (spans_zero and tick == 0):
            out.append(
                f'<line class="grid" x1="{tx:.1f}" y1="{top - 4:g}" x2="{tx:.1f}" '
                f'y2="{plot_bottom:g}"/>'
            )
        out.append(
            f'<text class="tick" x="{tx:.1f}" y="{plot_bottom + 16:g}" text-anchor="middle">'
            f"{_esc(text)}</text>"
        )
    if spans_zero:
        zx = x(0.0)
        out.append(
            f'<line class="zero" x1="{zx:.1f}" y1="{top - 4:g}" x2="{zx:.1f}" '
            f'y2="{plot_bottom:g}"/>'
        )
    out.append(
        f'<line class="axis" x1="{x0}" y1="{plot_bottom:g}" x2="{x1:.1f}" y2="{plot_bottom:g}"/>'
    )
    out.append(
        f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{plot_bottom + 34:g}" '
        f'text-anchor="middle">{_esc(axis_label)}</text>'
    )
    for i, row in enumerate(rows):
        cy = top + row_height * i + row_height / 2
        ty = cy + 4 + row.label_shift  # the baseline of the row's label and note
        role = " em" if emphasized and row.emphasis else ""
        if row.label:
            out.append(
                f'<text class="label" x="{label_width}" y="{ty:.1f}" text-anchor="end">'
                f"{_esc(_fit(row.label, label_width - LEFT))}</text>"
            )
        if row.lo is not None and row.hi is not None:
            out.append(
                f'<line class="ci{role}" x1="{x(row.lo):.1f}" y1="{cy:.1f}" x2="{x(row.hi):.1f}" '
                f'y2="{cy:.1f}"/>'
            )
        out.append(
            f'<circle class="dot{role}{small}" cx="{x(row.estimate):.1f}" cy="{cy:.1f}" '
            f'r="{dot_radius:g}"/>'
        )
        if row.note:
            out.append(f'<text class="note" x="{x1 + 12:.1f}" y="{ty:.1f}">{_esc(row.note)}</text>')
    out += foot
    out.append("</svg>")
    return "\n".join(out) + "\n"


def svg_height(svg: str) -> int:
    """The ``height`` attribute of a figure's root element."""
    return int(svg.split('height="', 1)[1].split('"', 1)[0])


def short_label(entry: str) -> str:
    """An entry name with a long bracketed run id cut to its first 4 characters."""
    name, sep, rest = entry.partition(" [")
    if not sep or not rest.endswith("]") or len(rest) <= 6:
        return entry
    return f"{name} [{rest[:4]}]"


@dataclass(frozen=True)
class Series:
    """One line: points ``(x, y, lo, hi)`` with optional vertical intervals."""

    label: str
    points: Sequence[tuple[float, float, float | None, float | None]]


def line_chart(
    series: Sequence[Series],
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    x_ticks: Sequence[float],
    y_domain: tuple[float, float],
    y_format: Callable[[float], str] = lambda v: f"{v:g}",
    width: int = 760,
    height: int = 380,
    footer: str = "",
    desc: str = "",
) -> str:
    """Up to three series on a log x axis, with point intervals, a legend, and end labels.

    ``height`` is the figure's height without the footer, which adds its own lines below.
    """
    if not 1 <= len(series) <= 3:
        raise ValueError("line_chart draws one to three series (the palette's all-pairs cap)")
    head, y_sub = _header(title, subtitle, width)
    legend_y = y_sub + 16
    left, top, bottom = 64, legend_y + 20, 52
    y0, y1 = height - bottom, top
    lo_d, hi_d = y_domain

    def y(v: float) -> float:
        return y0 - (min(max(v, lo_d), hi_d) - lo_d) / (hi_d - lo_d) * (y0 - y1)

    ends = [y(max(s.points)[1]) for s in series]
    # End labels only where the lines end apart; converging lines keep the legend alone.
    labelled = all(abs(a - b) >= 14 for i, a in enumerate(ends) for b in ends[i + 1 :])
    label_px = max(text_px(s.label, FONTS["label"][0]) for s in series)
    right = RIGHT_MARGIN + (10 + label_px if labelled else 24)
    x0, x1 = left, width - right
    lx0, lx1 = math.log(min(x_ticks)), math.log(max(x_ticks))

    def x(v: float) -> float:
        return x0 + (math.log(v) - lx0) / (lx1 - lx0) * (x1 - x0)

    # The x-axis title's baseline is 16 px above ``height``; a footer starts 20 px under it.
    foot, last = _footer(footer, width, height + 4) if footer else ([], height - 12.0)
    total = math.ceil(last + 12)
    names = ", ".join(s.label for s in series)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total}" '
        f'viewBox="0 0 {width} {total}" role="img" aria-labelledby="t d">',
        f'<title id="t">{_esc(title)}</title>',
        f'<desc id="d">{_esc(subtitle)} Lines: {_esc(names)}; each point has its interval.'
        + (f" {_esc(desc)}" if desc else "")
        + "</desc>",
        f"<style>{STYLE}</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{total}"/>',
        *head,
    ]
    for tick in nice_ticks(lo_d, hi_d):
        ty = y(tick)
        out.append(f'<line class="grid" x1="{x0}" y1="{ty:.1f}" x2="{x1}" y2="{ty:.1f}"/>')
        out.append(
            f'<text class="tick" x="{x0 - 8}" y="{ty + 4:.1f}" text-anchor="end">'
            f"{_esc(y_format(tick))}</text>"
        )
    out.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/>')
    for tick in x_ticks:
        out.append(
            f'<text class="tick" x="{x(tick):.1f}" y="{y0 + 16}" text-anchor="middle">'
            f"{tick:g}</text>"
        )
    out.append(
        f'<text class="tick" x="{(x0 + x1) / 2:.1f}" y="{y0 + 36}" text-anchor="middle">'
        f"{_esc(x_label)}</text>"
    )
    out.append(
        f'<text class="tick" x="16" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {(y0 + y1) / 2:.1f})">{_esc(y_label)}</text>'
    )
    legend_x = float(x0)
    for i, s in enumerate(series, start=1):
        out.append(
            f'<line class="line c{i}" x1="{legend_x:g}" y1="{legend_y - 4:g}" '
            f'x2="{legend_x + 18:g}" y2="{legend_y - 4:g}"/>'
        )
        out.append(
            f'<text class="label" x="{legend_x + 24:g}" y="{legend_y:g}">{_esc(s.label)}</text>'
        )
        legend_x += 44 + math.ceil(text_px(s.label, FONTS["label"][0]))
    for i, s in enumerate(series, start=1):
        pts = sorted(s.points)
        path = " ".join(f"{x(px):.1f},{y(py):.1f}" for px, py, _, _ in pts)
        out.append(f'<polyline class="line c{i}" points="{path}"/>')
        for px, py, lo, hi in pts:
            if lo is not None and hi is not None:
                out.append(
                    f'<line class="ci c{i}" x1="{x(px):.1f}" y1="{y(lo):.1f}" '
                    f'x2="{x(px):.1f}" y2="{y(hi):.1f}"/>'
                )
            out.append(f'<circle class="f{i} ring" cx="{x(px):.1f}" cy="{y(py):.1f}" r="4"/>')
        if labelled:
            end_x, end_y = pts[-1][0], pts[-1][1]
            out.append(
                f'<text class="label" x="{x(end_x) + 10:.1f}" y="{y(end_y) + 4:.1f}">'
                f"{_esc(s.label)}</text>"
            )
    out += foot
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _plan_id(path: str) -> str:
    """``prereg/0001-name.md`` as ``prereg/0001`` (a path of another shape is kept whole)."""
    match = re.fullmatch(r"(prereg/\d{4})-.+", path)
    return match.group(1) if match else path


def _plan(data: Mapping[str, Any]) -> tuple[str, str]:
    """The analysis plan and its amendment, if the results carry one: (short ids, full paths)."""
    plan, amendment = str(data["prereg"]), data.get("amendment")
    if not amendment:
        return _plan_id(plan), plan
    return (
        f"{_plan_id(plan)}, amended by {_plan_id(str(amendment))}",
        f"{plan}, amended by {amendment}",
    )


def _rel(path: Path) -> str:
    """``path`` relative to the repository (as given when it lies outside)."""
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def _provenance(path: Path, data: Mapping[str, Any]) -> tuple[str, str]:
    """(footer, description) naming a figure's source artifact and its analysis plan."""
    short, full = _plan(data)
    return (
        f"Source: {_rel(path)}; analysis plan {short}.",
        f"Drawn from {_rel(path)}; analysis plan {full}.",
    )


COMPONENT_NAMES = {"model:task": "model x task", "residual": "residual (logistic)"}


def e1_shares() -> tuple[str, list[Path]] | None:
    """Each variance component's share of the latent total, with its interval (E1)."""
    path = REPO / "artifacts" / "e1" / "variance_components.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    comps = sorted(data["components"], key=lambda c: -float(c["share"]))
    rows = []
    for c in comps:
        lo, hi = c.get("share_lo"), c.get("share_hi")
        note = f"{c['share']:.1%}" + ("" if lo is None or hi is None else f" [{lo:.1%}, {hi:.1%}]")
        rows.append(
            Row(
                label=COMPONENT_NAMES.get(str(c["name"]), str(c["name"])),
                estimate=float(c["share"]),
                lo=None if lo is None else float(lo),
                hi=None if hi is None else float(hi),
                note=note,
            )
        )
    top = max([r.hi if r.hi is not None else r.estimate for r in rows] + [0.05])
    domain_hi = nice_ticks(0.0, top)[-1]
    domain_hi = domain_hi if domain_hi >= top else domain_hi + nice_ticks(0.0, top)[1]
    level = round(100 * float(data["settings"]["level"]))
    footer, desc = _provenance(path, data)
    svg = interval_chart(
        rows,
        title=f"E1: share of latent-scale variance in task success, with {level}% intervals",
        subtitle=f"Logit GLMM on {data['n_runs']} local-arm runs (synthetic mock tasks).",
        axis_label="share of the total latent variance",
        domain=(0.0, domain_hi),
        tick_format=lambda v: f"{v:.0%}",
        row_height=22,
        label_width=170,
        footer=footer,
        desc=desc,
    )
    return svg, [path]


def e1_mde() -> tuple[str, list[Path]] | None:
    """Minimum detectable difference of a paired comparison by design (E1)."""
    path = REPO / "artifacts" / "e1" / "mde.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    by_runs: dict[int, list[tuple[float, float, float | None, float | None]]] = {}
    for r in data["rows"]:
        by_runs.setdefault(int(r["runs"]), []).append(
            (float(r["tasks"]), float(r["mde"]), r.get("lo"), r.get("hi"))
        )
    series = [
        Series(f"{k} run{'s' if k > 1 else ''} per task", pts) for k, pts in sorted(by_runs.items())
    ][:3]
    tasks = sorted({float(r["tasks"]) for r in data["rows"]})
    top = max(float(r["hi"] if r.get("hi") is not None else r["mde"]) for r in data["rows"])
    ticks = nice_ticks(0.0, top)
    domain_hi = ticks[-1] if ticks[-1] >= top else ticks[-1] + ticks[1]
    footer, desc = _provenance(path, data)
    svg = line_chart(
        series,
        title="E1: smallest success-rate gap a paired comparison detects (power 0.8, 5% level)",
        subtitle="Implied by the E1 fit at the reference configuration (synthetic mock tasks).",
        x_label="tasks in the benchmark (log scale)",
        y_label="minimum detectable difference",
        x_ticks=tasks,
        y_domain=(0.0, domain_hi),
        y_format=lambda v: f"{v:.2f}",
        footer=footer,
        desc=desc,
    )
    return svg, [path]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def e2_scores(board: str) -> tuple[str, list[Path]] | None:
    """Every entry's score with its 95% task-clustered interval, in rank order."""
    path = REPO / "artifacts" / "e2" / board / "results.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    primary = data["sets"]["primary"]
    rows = [
        Row(
            label=short_label(str(e["entry"])),
            estimate=float(e["score"]),
            lo=float(e["lo"]),
            hi=float(e["hi"]),
            note=f"{e['score']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]",
        )
        for e in primary["entries"]
    ]
    level = round(100 * float(primary["level"]))
    tasks = {int(e["n_tasks"]) for e in primary["entries"]}
    task_text = f"{min(tasks)} tasks" if len(tasks) == 1 else f"{min(tasks)} to {max(tasks)} tasks"
    footer, desc = _provenance(path, data)
    svg = interval_chart(
        rows,
        title=f"{BOARDS.get(board, board)}: score of each entry with its {level}% interval",
        subtitle=f"{len(rows)} entries in rank order, {task_text}; task-clustered t intervals.",
        axis_label="success rate (mean over tasks of the per-task mean)",
        domain=(0.0, 1.0),
        footer=footer,
        desc=desc,
    )
    return svg, [path]


def _signed(value: float) -> str:
    """A difference to 3 decimals with its sign, and 0.000 for one that rounds to zero."""
    return "0.000" if abs(value) < 0.0005 else f"{value:+.3f}"


@dataclass(frozen=True)
class _Gaps:
    """One board's adjacent pairs (prereg 0001, question 1) and what a gap figure needs."""

    path: Path
    data: Mapping[str, Any]
    pairs: Sequence[Mapping[str, Any]]
    level: int
    bound: float

    @property
    def separated(self) -> int:
        return sum(1 for p in self.pairs if p["supported"])

    def title(self, board: str) -> str:
        """The takeaway: how many adjacent pairs the paired intervals separate."""
        k, n = self.separated, len(self.pairs)
        verb = "is" if k == 1 else "are"
        return (
            f"{BOARDS.get(board, board)}: {k} of {n} adjacent pairs {verb} statistically separated"
        )

    def where(self) -> str:
        """Which pairs are separated, by rank, for the screen-reader description."""
        found = [_rank_pair(i) for i, p in enumerate(self.pairs) if p["supported"]]
        if not found:
            return "No adjacent pair is separated."
        return f"Separated pairs: {', '.join(found)}."


GAP_LEGEND = ("separated (the interval excludes zero)", "not separated")
GAP_AXIS = "difference in success rate, higher-ranked minus lower-ranked entry"
# Paired after the scoring rule, so a task where an entry has no scored run is left out.
GAP_PAIRING = (
    "Intervals are paired on the tasks where both entries have a scored run and clustered by task."
)
GAP_LABEL_WIDTH = 300  # the full gaps figure's label column, which names each row's pair

# The compact gaps figure (README's first image) draws on the shared palette with type sizes and
# marks of its own, so that it reads on a phone (COMPACT_WIDTH). Rows that are not separated take
# a neutral ink, --quiet, and separated rows keep the accent with heavier lines and larger dots,
# so that the separated pairs are what the eye finds first. --quiet clears 3:1 against the
# figure's surface and GitHub's page in both schemes, as every mark does; it is a neutral gray,
# drawn thinner and smaller than the accent. The zero line (2 px of ink2) is drawn over the
# neutral rows, every one of which crosses it, and under the separated ones, so it stays whole.
# Leader lines are 1 px of the muted ink.
COMPACT_STYLE = (
    PALETTE
    + "\n"
    + """
svg { --quiet: #8f8d87; }
@media (prefers-color-scheme: dark) {
  svg { --quiet: #6c6b67; }
}
text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.bg { fill: var(--surface); }
.title { fill: var(--ink); font-size: 16px; font-weight: 600; }
.sub { fill: var(--ink2); font-size: 13px; }
.key { fill: var(--ink2); font-size: 13px; }
.label { fill: var(--ink); font-size: 13px; }
.label.em { font-weight: 600; }
.note { fill: var(--ink2); font-size: 13px; font-variant-numeric: tabular-nums; }
.tick { fill: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
.foot { fill: var(--ink2); font-size: 13px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.zero { stroke: var(--ink2); stroke-width: 2; }
.ci { stroke: var(--quiet); stroke-width: 1.5; stroke-linecap: round; }
.dot { fill: var(--quiet); }
.ci.em { stroke: var(--s2); stroke-width: 3; }
.dot.em { fill: var(--s2); stroke: var(--surface); stroke-width: 1.5; }
.leader { fill: none; stroke: var(--muted); stroke-width: 1; }
""".strip()
)
# Size in pixels and boldness of each text class in COMPACT_STYLE, for the width estimate
# (``label em`` labels a separated pair).
COMPACT_FONTS: dict[str, tuple[float, bool]] = {
    "title": (16.0, True),
    "sub": (13.0, False),
    "key": (13.0, False),
    "label": (13.0, False),
    "label em": (13.0, True),
    "note": (13.0, False),
    "tick": (13.0, False),
    "foot": (13.0, False),
}
COMPACT_ROW = 6.0  # row height of the compact figure unless its labels or height limit decide
COMPACT_LINE = 17.0  # baseline distance of wrapped 13 px text in the compact figure
TEXT_MID = 4.5  # a 13 px line's baseline lies this far under the middle of its digits
BLOCK_LINE = 15.0  # baseline distance of a compact label's two lines (ranks, then numbers)
BLOCK_PITCH = 36.0  # least distance between the first baselines of two compact labels
BLOCK_SHIFT = 72.0  # how far a compact label may move off its row (a leader line joins them)
ROW_GAP = 4.0  # least distance between two labeled rows, so that their leader lines stay apart
DOT_REST, DOT_SEP = 2.0, 4.0  # dot radius of a row that is not separated, and of one that is


def _rank_pair(i: int) -> str:
    """Adjacent pair ``i`` (from 0) by the ranks of its entries: ``#1 vs #2``."""
    return f"#{i + 1} vs #{i + 2}"


def _pair_label(i: int, higher: str, room: float) -> str:
    """``#1 <higher entry> vs #2``, the entry's name cut (with an ellipsis) to fit ``room``.

    The row is the gap between the entry ranked ``i + 1`` and the one below it, so the label
    names the higher entry and gives both ranks; the lower entry's name opens the next row.
    """
    size = FONTS["label"][0]
    head, tail = f"#{i + 1} ", f" vs #{i + 2}"
    name = short_label(higher)
    full = f"{head}{name}{tail}"
    if text_px(full, size) <= room:
        return full
    return f"{head}{_fit(name, room - text_px(head + tail, size) - 0.01, size)}{tail}"


def spread(
    ys: Sequence[float], pitch: float, lo: float = -math.inf, hi: float = math.inf
) -> list[float]:
    """The positions nearest to ``ys`` (sorted) that keep their order, ``pitch`` apart, in bounds.

    Nearest in the least-squares sense: with ``z[k] = y[k] - k * pitch``, the spacing rule is
    that ``z`` never decreases, so pool adjacent violators on ``ys[k] - k * pitch`` gives the
    answer. Labels closer than ``pitch`` move apart as one block centered where their rows are.
    The bounds keep the first position at or above ``lo`` and the last at or below ``hi``, which
    holds every ``z`` inside one interval; the pooled ``z`` cut to that interval is the nearest
    answer that obeys them. ``ValueError`` when the positions do not fit between the bounds.
    """
    if ys and lo + (len(ys) - 1) * pitch > hi:
        raise ValueError(f"{len(ys)} positions {pitch:g} apart do not fit in [{lo:g}, {hi:g}]")
    blocks: list[list[float]] = []  # [sum, count] of each pooled run of targets
    for k, y in enumerate(ys):
        blocks.append([y - k * pitch, 1.0])
        while len(blocks) > 1 and blocks[-2][0] * blocks[-1][1] > blocks[-1][0] * blocks[-2][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    pooled = [total / count for total, count in blocks for _ in range(int(count))]
    last = hi - (len(ys) - 1) * pitch  # the largest z that keeps the last position in bounds
    return [min(max(z, lo), last) + k * pitch for k, z in enumerate(pooled)]


def _place_blocks(
    candidates: Sequence[tuple[int, float]], lo: float, hi: float
) -> dict[int, float]:
    """The candidate rows that get a compact label, each with its label's first baseline.

    ``candidates`` are (row, row middle) pairs from the top down, and a label would have its
    first line centered on its row. A candidate gets a label when its row lies at least
    ``ROW_GAP`` from every labeled row, and it and every label placed before it can keep
    ``BLOCK_PITCH`` between first baselines inside ``[lo, hi]`` (``spread``) with none moved
    more than ``BLOCK_SHIFT`` off its row; otherwise it is left out (its row keeps its color, and
    the full figure labels it).
    """
    chosen: list[tuple[int, float]] = []
    firsts: list[float] = []
    for row, middle in candidates:
        if any(abs(middle - m) < ROW_GAP for _, m in chosen):
            continue
        trial = [*chosen, (row, middle)]
        if lo + (len(trial) - 1) * BLOCK_PITCH > hi:
            break  # the column is full, for this candidate and every later one
        wants = [m + TEXT_MID for _, m in trial]
        placed = spread(wants, BLOCK_PITCH, lo, hi)
        if max(abs(p - w) for p, w in zip(placed, wants, strict=True)) <= BLOCK_SHIFT + 1e-9:
            chosen, firsts = trial, placed
    return {row: first for (row, _), first in zip(chosen, firsts, strict=True)}


def _gaps(board: str) -> _Gaps | None:
    path = REPO / "artifacts" / "e2" / board / "results.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    primary = data["sets"]["primary"]
    pairs = (primary.get("q1") or {}).get("pairs") or []
    if not pairs:  # results without adjacent pairs have no gap figure
        return None
    reach = max(max(abs(float(p["lo"])), abs(float(p["hi"]))) for p in pairs)
    bound = max(0.05, math.ceil(reach * 20) / 20)  # the next multiple of 0.05
    return _Gaps(path, data, pairs, round(100 * float(primary["level"])), bound)


def _gap_ticks(v: float) -> str:
    return f"{v:+.2f}" if v else "0"


def e2_gaps(board: str) -> tuple[str, list[Path]] | None:
    """Every adjacent pair's gap with its 95% paired, task-clustered interval, in rank order.

    A pair is separated (prereg 0001, question 1) when its interval excludes zero; the zero
    line is the plot's reference, separated pairs carry the accent color and the word
    "separated", and the title counts them. Each row's label names the higher-ranked entry
    and the ranks of both (``#1 <entry> vs #2``).
    """
    g = _gaps(board)
    if g is None:
        return None
    room = GAP_LABEL_WIDTH - LEFT
    rows = [
        Row(
            label=_pair_label(i, str(p["higher"]), room),
            estimate=float(p["difference"]),
            lo=float(p["lo"]),
            hi=float(p["hi"]),
            note=_signed(float(p["difference"])) + (" separated" if p["supported"] else ""),
            emphasis=bool(p["supported"]),
        )
        for i, p in enumerate(g.pairs)
    ]
    footer, desc = _provenance(g.path, g.data)
    svg = interval_chart(
        rows,
        title=g.title(board),
        subtitle=(
            f"Each row is the gap between neighboring entries with its {g.level}% paired, "
            "task-clustered interval."
        ),
        axis_label=GAP_AXIS,
        domain=(-g.bound, g.bound),
        tick_format=_gap_ticks,
        label_width=GAP_LABEL_WIDTH,
        legend=GAP_LEGEND,
        footer=footer,
        desc=f"{GAP_PAIRING} {g.where()} {desc}",
        quiet_rest=True,
    )
    return svg, [g.path]


def _compact_header(title: str, subtitle: str, legend: bool) -> tuple[list[str], float]:
    """The compact figure's title, subtitle, and legend as SVG, and the top of its plot.

    The legend is drawn when ``legend`` is true (some row is separated; with one group of rows
    there is nothing to tell apart). Each legend key wears the marks of the rows it names, and an
    entry that would cross the right margin starts a new line.
    """
    room = COMPACT_WIDTH - LEFT - RIGHT_MARGIN
    size, bold = COMPACT_FONTS["title"]
    out: list[str] = []
    y = 24.0
    for i, line in enumerate(wrap(title, room, size, bold=bold)):
        y += 20 if i else 0
        out.append(f'<text class="title" x="{LEFT}" y="{y:g}">{_esc(line)}</text>')
    for i, line in enumerate(wrap(subtitle, room, COMPACT_FONTS["sub"][0])):
        y += COMPACT_LINE if i else 20
        out.append(f'<text class="sub" x="{LEFT}" y="{y:g}">{_esc(line)}</text>')
    if not legend:
        return out, y + 18
    y += 22
    x = float(LEFT)
    for role, radius, text in ((" em", DOT_SEP, GAP_LEGEND[0]), ("", DOT_REST, GAP_LEGEND[1])):
        needed = 24 + text_px(text, COMPACT_FONTS["key"][0])
        if x > LEFT and x + needed > COMPACT_WIDTH - RIGHT_MARGIN:
            x, y = float(LEFT), y + COMPACT_LINE
        mid = y - TEXT_MID
        out += [
            f'<line class="ci{role}" x1="{x:.1f}" y1="{mid:g}" x2="{x + 18:.1f}" y2="{mid:g}"/>',
            f'<circle class="dot{role}" cx="{x + 9:.1f}" cy="{mid:g}" r="{radius:g}"/>',
            f'<text class="key" x="{x + 24:.1f}" y="{y:g}">{_esc(text)}</text>',
        ]
        x += needed + 16
    return out, y + 15


def _compact_label(i: int, pair: Mapping[str, Any]) -> tuple[str, str, bool]:
    """Pair ``i``'s compact label (its ranks, then gap and interval) and whether it separates."""
    separated = bool(pair["supported"])
    numbers = (
        f"{_signed(float(pair['difference']))} "
        f"[{_signed(float(pair['lo']))}, {_signed(float(pair['hi']))}]"
    )
    return _rank_pair(i) + (" separated" if separated else ""), numbers, separated


def _compact_rows(
    pairs: Sequence[Mapping[str, Any]],
    x: Callable[[float], float],
    middle: Callable[[int], float],
    top: float,
    bottom: float,
) -> list[str]:
    """The compact figure's rows as SVG: the neutral rows, the zero line, the separated rows."""

    def marks(i: int, role: str, radius: float) -> list[str]:
        p, y = pairs[i], middle(i)
        return [
            f'<line class="ci{role}" x1="{x(float(p["lo"])):.1f}" y1="{y:.1f}" '
            f'x2="{x(float(p["hi"])):.1f}" y2="{y:.1f}"/>',
            f'<circle class="dot{role}" cx="{x(float(p["difference"])):.1f}" cy="{y:.1f}" '
            f'r="{radius:g}"/>',
        ]

    out = [m for i, p in enumerate(pairs) if not p["supported"] for m in marks(i, "", DOT_REST)]
    zx = x(0.0)
    out.append(
        f'<line class="zero" x1="{zx:.1f}" y1="{top - 4:g}" x2="{zx:.1f}" y2="{bottom:.1f}"/>'
    )
    return out + [
        m for i, p in enumerate(pairs) if p["supported"] for m in marks(i, " em", DOT_SEP)
    ]


def e2_gaps_compact(board: str) -> tuple[str, list[Path]] | None:
    """The gaps figure narrow and short enough to lead README.md on a phone.

    It is ``COMPACT_WIDTH`` wide with text of 13 px or more, and at most ``COMPACT_HEIGHT`` tall.
    Each adjacent pair is a row ``COMPACT_ROW`` high, taller when the labels need the room and
    thinner when the height limit does. Rows that are not separated take a neutral ink and
    separated rows the accent (``COMPACT_STYLE``). The top pair and the separated pairs are
    labeled at the right in two lines (the ranks, then the gap and its interval), each label
    joined to its row by a leader line; a label that ``_place_blocks`` cannot place is left out,
    its row keeps its color, and the full figure labels every row.
    """
    g = _gaps(board)
    if g is None:
        return None
    width, size = COMPACT_WIDTH, COMPACT_FONTS["label"][0]
    room = width - LEFT - RIGHT_MARGIN
    title = g.title(board)
    subtitle = (
        "Each row is the gap between neighboring entries, top of the board first, "
        f"with its {g.level}% paired interval."
    )
    footer, provenance = _provenance(g.path, g.data)
    separated = any(p["supported"] for p in g.pairs)
    header, top = _compact_header(title, subtitle, separated)
    axis_lines = wrap(GAP_AXIS, room, COMPACT_FONTS["tick"][0])
    foot_lines = wrap(footer, room, COMPACT_FONTS["foot"][0])
    axis_at = 38.0  # the axis title's first baseline, under the plot
    foot_at = axis_at + COMPACT_LINE * (len(axis_lines) - 1) + 22  # the source's first baseline
    under = foot_at + COMPACT_LINE * (len(foot_lines) - 1) + 12  # from the plot to the edge
    candidates = [i for i, p in enumerate(g.pairs) if i == 0 or p["supported"]]
    n = len(g.pairs)
    # Labels stay beside the plot, clear of the tick labels: a first line at most centered on
    # the plot's top edge, a last baseline at most on its bottom edge. Rows are tall enough for
    # a label per candidate (or COMPACT_ROW), inside the height limit.
    needed = (len(candidates) - 1) * BLOCK_PITCH + TEXT_MID + BLOCK_LINE
    row = min(max(COMPACT_ROW, needed / n), (COMPACT_HEIGHT - 1 - top - under) / n)
    bottom = top + row * n

    def middle(i: int) -> float:
        return top + row * (i + 0.5)

    firsts = _place_blocks(
        [(i, middle(i)) for i in candidates], top + TEXT_MID, bottom - BLOCK_LINE
    )
    labels = {i: _compact_label(i, g.pairs[i]) for i in firsts}
    label_px = max(
        max(text_px(ranks, size, bold=em), text_px(numbers, size))
        for ranks, numbers, em in labels.values()
    )
    ticks = nice_ticks(-g.bound, g.bound)
    tick_text = [_gap_ticks(t) for t in ticks]
    tick_half = max(text_px(t, size) for t in tick_text) / 2
    # The labels' left edge: the start that would put the widest label's end on the margin,
    # less 1e-7 px, rounded down to the 0.1 px steps the SVG writes. Rounding to the nearest
    # step could put a label up to 0.05 px past the margin. And a label can end exactly on it
    # (two-digit ranks and "separated" do), where the last bit of text_px's sum, which Python
    # 3.11 and 3.12 round differently, would decide which side it falls on.
    lx = math.floor(10 * (width - RIGHT_MARGIN - label_px) - 1e-6) / 10
    x0, x1 = LEFT + tick_half, lx - 24  # the leader lines bend in the gap between them

    def x(v: float) -> float:
        return x0 + (min(max(v, -g.bound), g.bound) + g.bound) / (2 * g.bound) * (x1 - x0)

    height = math.ceil(bottom + under)
    groups = (
        f" Accent rows, drawn heavier: {GAP_LEGEND[0]}; neutral gray rows: {GAP_LEGEND[1]}."
        if separated
        else ""
    )
    description = (
        f"{subtitle}{groups} One row per item; the dot is the estimate and the line its interval. "
        f"{GAP_PAIRING} {g.where()} {provenance} The full figure labels every row."
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
        f'<title id="t">{_esc(title)}</title>',
        f'<desc id="d">{_esc(description)}</desc>',
        f"<style>{COMPACT_STYLE}</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}"/>',
        *header,
    ]
    for tick, text in zip(ticks, tick_text, strict=True):
        tx = x(tick)
        if tick:  # zero has its own line
            out.append(
                f'<line class="grid" x1="{tx:.1f}" y1="{top - 4:g}" x2="{tx:.1f}" '
                f'y2="{bottom:.1f}"/>'
            )
        out.append(
            f'<text class="tick" x="{tx:.1f}" y="{bottom + 18:.1f}" text-anchor="middle">'
            f"{_esc(text)}</text>"
        )
    out.append(
        f'<line class="axis" x1="{x0:.1f}" y1="{bottom:.1f}" x2="{x1:.1f}" y2="{bottom:.1f}"/>'
    )
    out += _compact_rows(g.pairs, x, middle, top, bottom)
    for i, first in firsts.items():  # leader lines, from the end of each interval to its label
        y, start = middle(i), min(x(float(g.pairs[i]["hi"])) + 4, x1 + 6)
        out.append(
            f'<polyline class="leader" points="{start:.1f},{y:.1f} {x1 + 6:.1f},{y:.1f} '
            f'{lx - 5:.1f},{first - TEXT_MID:.1f}"/>'
        )
    for i, first in firsts.items():
        ranks, numbers, em = labels[i]
        out += [
            f'<text class="label{" em" if em else ""}" x="{lx:.1f}" y="{first:.1f}">'
            f"{_esc(ranks)}</text>",
            f'<text class="note" x="{lx:.1f}" y="{first + BLOCK_LINE:.1f}">{_esc(numbers)}</text>',
        ]
    widest = max(text_px(t, size) for t in axis_lines)
    center = min(max((x0 + x1) / 2, LEFT + widest / 2), width - RIGHT_MARGIN - widest / 2)
    out += [
        f'<text class="tick" x="{center:.1f}" y="{bottom + axis_at + COMPACT_LINE * k:.1f}" '
        f'text-anchor="middle">{_esc(text)}</text>'
        for k, text in enumerate(axis_lines)
    ]
    out += [
        f'<text class="foot" x="{LEFT}" y="{bottom + foot_at + COMPACT_LINE * k:.1f}">'
        f"{_esc(text)}</text>"
        for k, text in enumerate(foot_lines)
    ]
    out.append("</svg>")
    return "\n".join(out) + "\n", [g.path]


FIGURES_BUILDERS: dict[str, Callable[[], tuple[str, list[Path]] | None]] = {
    "e1-shares.svg": e1_shares,
    "e1-mde.svg": e1_mde,
    "e2-tb2-scores.svg": lambda: e2_scores("tb2"),
    "e2-epoch-swebench-scores.svg": lambda: e2_scores("epoch-swebench"),
    "e2-tb2-gaps.svg": lambda: e2_gaps("tb2"),
    "e2-tb2-gaps-compact.svg": lambda: e2_gaps_compact("tb2"),
    "e2-epoch-swebench-gaps.svg": lambda: e2_gaps("epoch-swebench"),
}


def build() -> tuple[dict[str, str], dict[str, Any]]:
    """(figure name -> SVG text, manifest) for every figure whose artifacts exist."""
    figures: dict[str, str] = {}
    manifest: dict[str, Any] = {"generator": "python -m noisefloor.report", "figures": {}}
    skipped = []
    for name, builder in FIGURES_BUILDERS.items():
        made = builder()
        if made is None:
            skipped.append(name)
            continue
        svg, sources = made
        figures[name] = svg
        manifest["figures"][name] = {
            "sha256": hashlib.sha256(svg.encode()).hexdigest(),
            "sources": {p.relative_to(REPO).as_posix(): _sha(p) for p in sources},
        }
    manifest["skipped"] = skipped
    return figures, manifest


def stale_outputs(figures: Mapping[str, str], manifest_text: str) -> list[str]:
    """Every output a write would change or that no generator makes, with the reason.

    Nothing is written. Covers the figures and manifest in ``docs/figures/`` and the
    leaderboard confidence reports in ``docs/leaderboards/``. A write never deletes, so an
    output that no banked artifact makes stays listed until it is deleted by hand.
    """
    found: list[str] = []
    for name, svg in figures.items():
        path = FIGURES / name
        if not path.exists():
            found.append(f"{_rel(path)}: missing")
        elif path.read_text() != svg:
            found.append(f"{_rel(path)}: differs from what the artifacts give now")
    if FIGURES.exists():
        found += [
            f"{_rel(p)}: "
            + (
                "its artifact is missing, so the build skips it"
                if p.name in FIGURES_BUILDERS
                else "no figure builder makes it"
            )
            for p in sorted(FIGURES.glob("*.svg"))
            if p.name not in figures
        ]
    manifest = FIGURES / "manifest.json"
    if not manifest.exists():
        found.append(f"{_rel(manifest)}: missing")
    elif manifest.read_text() != manifest_text:
        found.append(f"{_rel(manifest)}: differs from what the artifacts give now")
    return found + leaderboards.stale_reports(repo=REPO)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m noisefloor.report [--check]``."""
    parser = argparse.ArgumentParser(description="figures from banked artifacts")
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; list stale figures and leaderboard reports and exit 1 if any",
    )
    args = parser.parse_args(argv)
    figures, manifest = build()
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    if args.check:
        stale = stale_outputs(figures, text)
        for line in stale:
            print(f"report: stale {line}")
        if stale:
            print(
                f"report: STALE {len(stale)} outputs; regenerate with python -m noisefloor.report "
                "(figures) and python -m noisefloor.reanalysis report (leaderboard reports), and "
                "delete any output that no banked artifact makes"
            )
            return 1
        print("report: figures current; leaderboard reports current")
        return 0
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, svg in figures.items():
        (FIGURES / name).write_text(svg)
    (FIGURES / "manifest.json").write_text(text)
    print(f"report: wrote {len(figures)} figures; skipped {manifest['skipped'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
