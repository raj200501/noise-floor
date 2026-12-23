"""tools/refdoc.py renders docs/REFERENCES.md from the banked citation record."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Line starts that CommonMark reads as a new block inside a list item or paragraph. Written out
# here rather than taken from refdoc.BLOCK_START, so the test does not check the code with itself.
INTERRUPTS = re.compile(
    r"^(?:[-+*](?:\s|$)|1[.)](?:\s|$)|#{1,6}(?:\s|$)|>|```|~~~|<|[=-]+\s*$|(?:[-*_]\s*){3,}$)"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tools_refdoc", ROOT / "tools" / "refdoc.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


refdoc = _load()


def _record() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(
        (ROOT / "artifacts" / "citecheck.json").read_text(encoding="utf-8")
    )
    return doc


def _ref(key: str, **over: object) -> dict[str, object]:
    ref: dict[str, object] = {
        "key": key,
        "url": f"https://example.org/{key}",
        "final_url": f"https://example.org/{key}",
        "http_status": 200,
        "title": f"Title {key}",
        "authors": ["A One"],
        "year": 2020,
        "retrieved": "2026-01-02",
        "content_sha256": "ab" * 32,
        "verified": True,
        "note": "n",
        "summary": {"text": "t", "based_on": "abstract page", "unconfirmed": []},
    }
    ref.update(over)
    return ref


def _write(root: Path, doc: dict[str, object]) -> None:
    (root / "artifacts").mkdir(parents=True)
    (root / "artifacts" / "citecheck.json").write_text(json.dumps(doc), encoding="utf-8")


def _top_level_lists(text: str) -> list[tuple[str, dict[str, Any], list[str]]]:
    """(list token type, its attributes, inline text of each item) for each top-level list."""
    from markdown_it import MarkdownIt

    lists: list[tuple[str, dict[str, Any], list[str]]] = []
    inside = False
    for token in MarkdownIt("commonmark").parse(text):
        if token.level == 0 and token.type in ("ordered_list_open", "bullet_list_open"):
            lists.append((token.type, dict(token.attrs), []))
            inside = True
        elif token.level == 0 and token.type in ("ordered_list_close", "bullet_list_close"):
            inside = False
        elif inside and token.type == "list_item_open" and token.level == 1:
            lists[-1][2].append("")
        elif inside and token.type == "inline":
            lists[-1][2][-1] += token.content + "\n"
    return lists


def test_committed_file_matches_render() -> None:
    assert refdoc.main(["--check"]) == 0


def test_every_banked_reference_and_drop_is_listed() -> None:
    doc = _record()
    text = (ROOT / "docs" / "REFERENCES.md").read_text(encoding="utf-8")
    for ref in doc["references"]:
        assert ref["url"] in text
        assert f"`{ref['key']}`" in text
        assert f"Checked {ref['retrieved']}" in text
    for ref in doc["dropped"]:
        assert ref["url"] in text
    assert f"## Verified ({len(doc['references'])})" in text
    assert f"## Dropped ({len(doc['dropped'])})" in text


def test_no_em_dash() -> None:
    assert "\u2014" not in (ROOT / "docs" / "REFERENCES.md").read_text(encoding="utf-8")


def test_wrapped_lines_continue_their_list_item() -> None:
    """Each line of an entry is either its 'N. ' line or indented by exactly that marker width."""
    doc = _record()
    text = refdoc.render(doc)
    section = text[text.index("## Verified") : text.index("## Differences from the brief")]
    number, pad = 0, ""
    for line in section.splitlines()[1:]:
        if not line.strip():
            continue
        marker = f"{number + 1}. "
        if line.startswith(marker):
            number, pad = number + 1, " " * len(marker)
            continue
        assert number, line
        assert line.startswith(pad) and not line[len(pad)].isspace(), line
        assert not INTERRUPTS.match(line[len(pad) :]), line
    assert number == len(doc["references"])


def test_render_parses_as_one_list_per_section() -> None:
    doc = _record()
    lists = _top_level_lists(refdoc.render(doc))
    ordered = [entry for entry in lists if entry[0] == "ordered_list_open"]
    assert len(ordered) == 1
    _, attrs, items = ordered[0]
    assert attrs.get("start", 1) == 1
    refs = sorted(doc["references"], key=lambda r: str(r["key"]).lower())
    assert len(items) == len(refs)
    for ref, item in zip(refs, items, strict=True):
        assert item.startswith(f"`{ref['key']}`: "), item
        for part in (ref["url"], f"Checked {ref['retrieved']}", str(ref["year"])):
            assert part in item, (part, item)
    kind, _, dropped_items = lists[-1]
    assert kind == "bullet_list_open"
    dropped = sorted(doc["dropped"], key=lambda r: str(r["key"]).lower())
    assert len(dropped_items) == len(dropped)
    for ref, item in zip(dropped, dropped_items, strict=True):
        assert item.startswith(f"{ref['key']}, {ref['url']} "), item


def test_no_doubled_punctuation() -> None:
    text = refdoc.render(_record())
    assert not re.search(r"(?<!\.)\.\.(?!\.)", text)
    assert "?." not in text and "!." not in text


def test_end_adds_a_period_only_when_missing() -> None:
    assert refdoc.end("Ivanova, Desi R.") == "Ivanova, Desi R."
    assert refdoc.end("Resolve Real-World GitHub Issues?") == "Resolve Real-World GitHub Issues?"
    assert refdoc.end("Wow!") == "Wow!"
    assert refdoc.end("et al. (8 authors)") == "et al. (8 authors)."


def test_end_ignores_trailing_space_and_keeps_an_ellipsis() -> None:
    assert refdoc.end("A title. ") == "A title."
    assert refdoc.end("Is it?\n") == "Is it?"
    assert refdoc.end("To be continued\u2026") == "To be continued\u2026"
    assert refdoc.end("plain ") == "plain."


def test_banked_text_with_closing_punctuation_never_doubles_it() -> None:
    ref = _ref(
        "x",
        authors=["Ivanova, Desi R. "],
        title="Can it?  ",
        summary={"text": "t", "based_on": "the abstract. ", "unconfirmed": []},
        also_read=[{"url": "https://example.org/a."}],
    )
    drop = _ref("y", dropped="the page would not open. ")
    text = refdoc.render({"references": [ref, drop]})
    assert not re.search(r"\.\s*\.", text.replace("...", "")), text
    assert not re.search(r"[?!]\s*\.", text), text
    assert "Also read: https://example.org/a.\n" in text


def test_block_start_word_stays_on_the_line_before() -> None:
    # "10. " plus 92 letters fills the first line to WIDTH, so the next word wraps.
    full = "a" * 92
    assert refdoc.wrap_block(f"{full} plain", "10. ", "    ") == [f"10. {full}", "    plain"]
    assert len(f"10. {full}") == refdoc.WIDTH
    for word in ("1.", "2026.", "-", "+", "#", ">", "<b>", "```"):
        lines = refdoc.wrap_block(f"{full} {word} tail", "10. ", "    ")
        assert lines == [f"10. {full} {word}", "    tail"], lines
    for last in ("2026.", "--", "==", "***"):
        assert refdoc.wrap_block(f"{full} {last}", "1. ", "   ") == [f"1. {full} {last}"]


def test_sorted_and_per_entry_dates() -> None:
    doc = {
        "references": [_ref("zeta", retrieved="2026-03-04"), _ref("alpha")],
        "dropped": [],
    }
    text = refdoc.render(doc)
    assert text.index("Title alpha") < text.index("Title zeta")
    assert "Checked 2026-03-04" in text and "Checked 2026-01-02" in text


def test_redirect_and_long_author_list_shown() -> None:
    authors = [f"Person {i}" for i in range(10)]
    ref = _ref("r", final_url="https://example.org/final", authors=authors)
    text = refdoc.render({"references": [ref], "dropped": []})
    assert "(redirects to https://example.org/final)" in text
    assert "et al. (10 authors)." in text
    assert "Person 9" not in text


def test_check_mode_writes_nothing_and_flags_stale(tmp_path: Path) -> None:
    _write(tmp_path, {"references": [_ref("a")], "dropped": []})
    out = tmp_path / "docs" / "REFERENCES.md"
    assert refdoc.main(["--root", str(tmp_path), "--check"]) == 1
    assert not out.exists()
    assert refdoc.main(["--root", str(tmp_path)]) == 0
    assert refdoc.main(["--root", str(tmp_path), "--check"]) == 0
    out.write_text(out.read_text(encoding="utf-8") + "edit\n", encoding="utf-8")
    before = out.read_text(encoding="utf-8")
    assert refdoc.main(["--root", str(tmp_path), "--check"]) == 1
    assert out.read_text(encoding="utf-8") == before
