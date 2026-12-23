"""tools/refdoc.py renders docs/REFERENCES.md from the banked citation record."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("refdoc", ROOT / "tools" / "refdoc.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["refdoc"] = module
    spec.loader.exec_module(module)
    return module


refdoc = _load()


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


def test_committed_file_matches_render() -> None:
    assert refdoc.main(["--check"]) == 0


def test_every_banked_reference_and_drop_is_listed() -> None:
    doc = json.loads((ROOT / "artifacts" / "citecheck.json").read_text(encoding="utf-8"))
    text = (ROOT / "docs" / "REFERENCES.md").read_text(encoding="utf-8")
    for ref in doc["references"]:
        assert ref["url"] in text
        assert f"Checked {ref['retrieved']}" in text
    for ref in doc["dropped"]:
        assert ref["url"] in text
    assert f"## Verified ({len(doc['references'])})" in text
    assert f"## Dropped ({len(doc['dropped'])})" in text


def test_no_em_dash() -> None:
    assert "\u2014" not in (ROOT / "docs" / "REFERENCES.md").read_text(encoding="utf-8")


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
    assert "et al. (10 authors)" in text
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
