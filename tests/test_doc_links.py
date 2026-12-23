"""Links between the repository's Markdown files resolve on GitHub.

Every inline link or image, reference definition, and HTML href or src in a tracked .md file
that points into the repository must name a tracked file, or a directory that holds tracked
files, because a visitor on GitHub sees only those. Links written as this repository's own
GitHub URLs (the package page uses them) must name a tracked path too. A fragment on a Markdown
target must be one of its headings, slugged the way GitHub slugs them, or an explicit id or name
anchor. Fenced code, inline code, and HTML comments are skipped, external links are not
fetched, and a relative link that climbs above the repository root is left alone, because
GitHub resolves it to a page of the site (``../../issues`` from the README is the issue list).
"""

import re
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/raj200501/noise-floor"
# A backtick fence's info string has no backtick (CommonMark), so a line that opens with an
# inline span such as ```json x``` is prose, not a fence.
FENCE = re.compile(r"^\s*(`{3,}(?=[^`]*$)|~{3,})")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
COMMENT = re.compile(r"<!--.*?-->", re.S)
LINK = re.compile(
    r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
REF_DEF = re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s.*)?$")
HTML_TARGET = re.compile(
    r"""<(?:a|img|source)\b[^>]*?\b(?:href|src)\s*=\s*["']([^"']+)["']""", re.I
)
HTML_ANCHOR = re.compile(r"""<[a-z][^>]*?\b(?:id|name)\s*=\s*["']([^"']+)["']""", re.I)
HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
SETEXT = re.compile(r"^(?:=+|-+)[ \t]*$")
LIST_OR_TABLE = ("-", "*", "|", ">")  # a line under one of these is not a setext heading
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
OWN_URL = re.compile(re.escape(REPO_URL) + r"/(?:blob|tree)/main/([^#?]*)")


def _tracked() -> set[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    return {p for p in out.split("\0") if p}


def _prose_lines(text: str) -> list[str]:
    """The lines outside fenced code, with HTML comments blanked (line numbers kept).

    As in CommonMark, a backtick fence's info string holds no backtick, and a fence closes only on
    a line of the same character, at least as long as the opening fence, with nothing after it.
    """
    text = COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    lines, fence = [], ""
    for line in text.split("\n"):
        m = FENCE.match(line)
        if not fence and m:
            fence = m.group(1)
            lines.append("")
        elif fence:
            closing = line.strip()
            if closing == fence[0] * len(closing) and len(closing) >= len(fence):
                fence = ""
            lines.append("")
        else:
            lines.append(line)
    return lines


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: its rendered text, lowercased, punctuation dropped."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"<[^>]+>", "", text)
    text = CODE_SPAN.sub(lambda m: m.group(2), text)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])", r"\2", text)
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    seen: Counter[str] = Counter()
    found: set[str] = set()
    previous = ""
    for line in _prose_lines(path.read_text(encoding="utf-8")):
        m = HEADING.match(line)
        title = m.group(1) if m else None
        underlined = title is None and SETEXT.match(line) is not None
        if underlined and previous.strip() and not previous.lstrip().startswith(LIST_OR_TABLE):
            title = previous.strip()
        if title is not None:
            base = _slug(title)
            found.add(base if seen[base] == 0 else f"{base}-{seen[base]}")
            seen[base] += 1
        previous = line
    text = COMMENT.sub("", path.read_text(encoding="utf-8"))
    return found | set(HTML_ANCHOR.findall(text))


def _targets(line: str) -> list[str]:
    scan = CODE_SPAN.sub(lambda m: " " * len(m.group(0)), line)
    found = LINK.findall(scan) + HTML_TARGET.findall(scan)
    ref = REF_DEF.match(scan)
    return found + ([ref.group(1)] if ref else [])


def _resolve(base: PurePosixPath, target: str) -> str | None:
    parts: list[str] = []
    joined = PurePosixPath(target.lstrip("/")) if target.startswith("/") else base / target
    for part in joined.parts:
        if part == "..":
            if not parts:
                return None
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts)


def _is_tracked(path: str, tracked: set[str]) -> bool:
    path = path.rstrip("/")
    return path in ("", ".") or path in tracked or any(p.startswith(path + "/") for p in tracked)


def test_the_slugs_follow_github() -> None:
    assert _slug("G5 Library validity (E0)") == "g5-library-validity-e0"
    assert _slug("9. Verify everything in one command") == "9-verify-everything-in-one-command"
    assert _slug("`make verify`: *one* command") == "make-verify-one-command"
    assert _slug("[Data](docs/DATA.md) and **snapshots**") == "data-and-snapshots"
    assert _slug("A, B & C") == "a-b--c"


def test_a_line_that_opens_with_an_inline_span_is_not_a_fence() -> None:
    text = "```json x``` names the digest.\n\n## After the span\n\n```bash\nmake ci\n```\n## Last"
    assert _prose_lines(text) == [
        "```json x``` names the digest.",
        "",
        "## After the span",
        "",
        "",
        "",
        "",
        "## Last",
    ]


def test_relative_links_and_anchors_resolve() -> None:
    tracked = _tracked()
    anchors: dict[str, set[str]] = {}
    problems = []
    for md in sorted(p for p in tracked if p.endswith(".md")):
        base = PurePosixPath(md).parent
        lines = _prose_lines((ROOT / md).read_text(encoding="utf-8"))
        for number, line in enumerate(lines, 1):
            for target in _targets(line):
                own = OWN_URL.match(target)
                if own:
                    if not _is_tracked(own.group(1), tracked):
                        problems.append(f"{md}:{number}: {target} names no tracked path")
                    continue
                if SCHEME.match(target):
                    continue
                path, _, fragment = target.partition("#")
                resolved = _resolve(base, path) if path else md
                if resolved is None:
                    continue  # above the root: a GitHub page, not a file of the repository
                if not _is_tracked(resolved, tracked):
                    problems.append(f"{md}:{number}: {target} names no tracked path")
                    continue
                if fragment and resolved.endswith(".md") and (ROOT / resolved).is_file():
                    if resolved not in anchors:
                        anchors[resolved] = _anchors(ROOT / resolved)
                    if fragment not in anchors[resolved]:
                        problems.append(f"{md}:{number}: {target} has no anchor #{fragment}")
    assert problems == []
