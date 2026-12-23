import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from evalstats import EvalResults
from noisefloor import claims
from noisefloor.reanalysis import __main__ as cli
from noisefloor.reanalysis import e2, epoch, report, tb2

REPO = Path(__file__).resolve().parent.parent


def synthetic_trials(
    n_subs: int = 4, n_tasks: int = 6, k: int = 3, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic TB2-shaped tables (mock data)."""
    rng = np.random.default_rng(seed)
    subs = [*["Alpha__m", "Beta__m", "Gamma__m", "OB-1_x", "Delta__m"][:n_subs], "Ledger__m"]
    rows, jobs = [], []
    for si, sub in enumerate(subs):
        job = f"job{si}"
        for t in range(n_tasks):
            for r in range(k):
                outcome = float(rng.random() < 0.3 + 0.1 * si)
                status = "ok" if rng.random() > 0.15 else "timeout"
                rows.append(
                    {
                        "submission": sub,
                        "job": job,
                        "trial": f"task{t}__{si}{r}",
                        "task": f"task{t}",
                        "reward": outcome,
                        "outcome": outcome,
                        "exception": "" if status == "ok" else "AgentTimeoutError",
                        "status": status,
                    }
                )
        datasets = (
            "terminal-bench/terminal-bench-2-1@None" if sub == "Ledger__m" else "terminal-bench@2.0"
        )
        jobs.append(
            {
                "submission": sub,
                "job": job,
                "n_total_trials": n_tasks * k + 1,
                "n_listed": n_tasks * k,
                "n_unlisted": 1,
                "datasets": datasets,
                "tb20": e2.is_tb20(datasets),
            }
        )
    return pd.DataFrame(rows, columns=tb2.COLUMNS), pd.DataFrame(jobs)


@pytest.fixture
def sandbox_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(e2, "REPO", tmp_path)
    monkeypatch.setattr(e2, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(e2, "TB2_SNAPSHOT", tmp_path / "data" / "tb2")
    monkeypatch.setattr(e2, "EPOCH_SNAPSHOT", tmp_path / "data" / "epoch")
    monkeypatch.setattr(e2, "N_BOOT", 300)
    trials, jobs = synthetic_trials()
    snap = tmp_path / "data" / "tb2"
    files = {}
    for name, frame in (("trials", trials), ("jobs", jobs)):
        path = snap / f"{name}.csv.gz"
        files[f"data/tb2/{name}.csv.gz"] = tb2.write_table(frame, path)
    man = {
        "board": "tb2",
        "files": files,
        "submissions": [*sorted(set(trials.submission)), "Crux__m"],
        "snapshot": "data/tb2/trials.csv.gz",
        "sha256": files["data/tb2/trials.csv.gz"],
    }
    (tmp_path / "artifacts" / "e2" / "tb2").mkdir(parents=True)
    (tmp_path / "artifacts" / "e2" / "tb2" / "manifest.json").write_text(json.dumps(man))
    rng = np.random.default_rng(1)
    rows = []
    for e in range(4):
        for t in range(30):
            status = "infra_error" if (e == 1 and t == 0) else ("timeout" if t == 3 else "ok")
            rows.append(
                {
                    "entry": f"model{e} [L{e}]",
                    "model": f"m{e}",
                    "log_id": f"L{e}",
                    "task": f"inst{t}",
                    "run": "1",
                    "outcome": float(rng.random() < 0.4 + 0.1 * e),
                    "status": status,
                    "status_reason": "" if status == "ok" else status,
                }
            )
    samples = pd.DataFrame(rows, columns=epoch.COLUMNS)
    esnap = tmp_path / "data" / "epoch"
    sha = epoch.write_table(samples, esnap / "samples.csv.gz")
    (tmp_path / "artifacts" / "e2" / "epoch-swebench").mkdir(parents=True)
    (tmp_path / "artifacts" / "e2" / "epoch-swebench" / "manifest.json").write_text(
        json.dumps(
            {
                "board": "epoch-swebench",
                "files": {"data/epoch/samples.csv.gz": sha},
                "snapshot": "data/epoch/samples.csv.gz",
                "sha256": sha,
            }
        )
    )
    return tmp_path


def test_dataset_helpers() -> None:
    cfg = {"datasets": [{"name": "terminal-bench", "version": "2.0"}, {"path": "/x/tb2"}, "junk"]}
    assert e2.job_datasets(cfg) == "terminal-bench@2.0;path:/x/tb2"
    assert e2.job_datasets({}) == ""
    assert e2.is_tb20("terminal-bench@2.0") and not e2.is_tb20(
        "terminal-bench/terminal-bench-2-1@None"
    )
    assert e2.is_tb20("path:/work/wecode-tb2-4-30-5")


def test_tb2_frame_exclusions() -> None:
    trials, jobs = synthetic_trials()
    frame, excluded = e2.tb2_frame(trials, jobs, [*sorted(set(trials.submission)), "Crux__m"])
    assert set(excluded) == {"OB-1_x", "Ledger__m", "Crux__m"}
    assert "maintainers" in excluded["OB-1_x"] and "2.0" in excluded["Ledger__m"]
    assert "result.json" in excluded["Crux__m"]
    assert set(frame["model"]) == {"Alpha__m", "Beta__m", "Gamma__m"}


def test_analyze_verify_and_report(sandbox_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = e2.analyze()
    tb = results["tb2"]
    assert tb["excluded_entries"].keys() == {"OB-1_x", "Ledger__m", "Crux__m"}
    primary = tb["sets"]["primary"]
    assert primary["n_entries"] == 3 and primary["q1"]["n_pairs"] == 2
    assert 0 <= primary["q1"]["n_supported"] <= 2
    assert primary["q1"]["label"] in ("mostly resolved", "mostly unresolved")
    scores = [e["score"] for e in primary["entries"]]
    assert scores == sorted(scores, reverse=True)
    assert all(e["pooled_score"] < e["score"] + 1e-12 for e in primary["entries"])
    assert len(primary["q2"]["intervals"]) == 3 and primary["q3"]["n_pairs"] == 2
    ep = results["epoch-swebench"]["sets"]["primary"]
    assert ep["n_entries"] == 4 and ep["n_runs"] == 4 * 30 - 1
    bounds = json.loads((sandbox_repo / "artifacts" / "e3" / "bounds.json").read_text())
    assert [x["source"] for x in bounds["entries"]] == ["tb2", "epoch-swebench"]
    assert e2.verify() == []
    path = sandbox_repo / "artifacts" / "e2" / "tb2" / "results.json"
    good = path.read_text()
    # A last-digit change in one float is named with both values and the gap (REPRO-1).
    tree = json.loads(good)
    crit = tree["sets"]["primary"]["q2"]["critical_value"]
    nudged = crit * (1 + 1e-15)
    assert nudged != crit
    tree["sets"]["primary"]["q2"]["critical_value"] = nudged
    path.write_text(e2._canonical(tree))
    [problem] = e2.verify(("tb2",))
    gap = abs(crit - nudged)
    assert problem.splitlines() == [
        "tb2: recomputed results differ from the banked results.json",
        f"    /sets/primary/q2/critical_value: banked {nudged!r}, fresh {crit!r} "
        f"(abs {gap:.2g}, rel {gap / nudged:.2g})",
    ]
    path.write_text(good.replace('"n_entries": 3', '"n_entries": 4'))
    assert any("differ" in p for p in e2.verify(("tb2",)))
    path.write_text(good)
    assert e2.verify() == []
    snap = sandbox_repo / "data" / "tb2" / "jobs.csv.gz"
    snap.write_bytes(b"tampered")
    with pytest.raises(OSError):
        e2.verify(("tb2",))
    monkeypatch.setattr(report, "REPO", sandbox_repo)
    md = report.render(
        "tb2",
        results["tb2"],
        {
            "source_url": "u",
            "revision": "r",
            "license": "Apache-2.0",
            "snapshot": "s",
            "sha256": "h",
            "retrieved": "d",
        },
    )
    assert "## Adjacent pairs" in md and "Excluded entries" in md and "\u2014" not in md
    (sandbox_repo / "artifacts" / "e2" / "epoch-swebench" / "results.json").write_text(
        json.dumps(results["epoch-swebench"])
    )
    paths = report.write_reports(("epoch-swebench",))
    assert paths[0].name == "epoch-swebench.md" and "Epoch" in paths[0].read_text()


def test_verify_compares_the_e3_bounds(sandbox_repo: Path) -> None:
    """Each verified board's bounds.json entry, and the whole file once every board is verified."""
    e2.analyze()
    path = sandbox_repo / "artifacts" / "e3" / "bounds.json"
    good = path.read_text()
    tree = json.loads(good)
    n = tree["entries"][0]["n_identified"]
    tree["entries"][0]["n_identified"] = n + 5
    path.write_text(e2._canonical(tree))
    # Named once, as its entry: the whole-file check does not repeat it.
    assert e2.verify() == [
        "artifacts/e3/bounds.json entry for tb2 differs from its recomputed q3\n"
        f"    /entries/0/n_identified: banked {n + 5}, fresh {n} (abs 5, rel {5 / (n + 5):.2g})"
    ]
    assert e2.verify(("epoch-swebench",)) == []
    assert e2.verify_artifacts(("tb2",)).differing == {
        "artifacts/e3/bounds.json": (tree, json.loads(good))
    }
    # Outside the board entries, only the whole-file check (every board verified) can see it.
    tree = json.loads(good)
    tree["confirmatory"] = False
    path.write_text(e2._canonical(tree))
    assert e2.verify(("tb2",)) == []
    [problem] = e2.verify()
    assert problem.splitlines() == [
        "artifacts/e3/bounds.json differs from the file analyze() writes from the recomputed "
        "results",
        "    /confirmatory: banked false, fresh true",
    ]
    # Entries in another order, an entry missing, other sources' entries, and formatting.
    tree = json.loads(good)
    path.write_text(e2._canonical({**tree, "entries": tree["entries"][::-1]}))
    [problem] = e2.verify()
    order = "    entries by source: banked epoch-swebench, tb2; recomputed tb2, epoch-swebench"
    assert problem.splitlines()[1] == order
    path.write_text(e2._canonical({**tree, "entries": tree["entries"][1:]}))
    problems = e2.verify()
    assert problems[0] == "artifacts/e3/bounds.json has 0 entries for tb2; expected one"
    order = "    entries by source: banked epoch-swebench; recomputed tb2, epoch-swebench"
    assert problems[1].splitlines()[1] == order and len(problems) == 2
    e1_entry = {"source": "e1", "analysis_set": "primary", "n_pairs": 1}
    path.write_text(e2._canonical({**tree, "entries": [e1_entry, *tree["entries"]]}))
    assert e2.verify() == []
    path.write_text(json.dumps(tree, indent=2, sort_keys=True))
    assert e2.verify() == [
        "artifacts/e3/bounds.json differs from the file analyze() writes from the recomputed "
        "results\n    every value is equal; only the file's formatting differs"
    ]
    path.write_text("not json")
    assert e2.verify(("tb2",)) == ["artifacts/e3/bounds.json is missing or not valid JSON"]
    path.write_text('{"entries": 3}')
    assert e2.verify(("tb2",)) == ["artifacts/e3/bounds.json has no list of entries"]


def test_differences_name_each_json_pointer() -> None:
    banked = {"a/b": 1, "m~n": [1.0, 2], "same": {"x": None}, "gone": {"p": [], "q": 1}, "t": 1}
    fresh = {"a/b": 1.0, "m~n": [1.0, 2, 3], "same": {"x": None}, "new": True, "t": [1]}
    shown = [d.describe() for d in e2.differences(banked, fresh)]
    assert shown == [
        "/a~1b: banked 1, fresh 1.0 (abs 0, rel 0)",
        "/gone/p: banked [], fresh (absent)",
        "/gone/q: banked 1, fresh (absent)",
        "/m~0n/2: banked (absent), fresh 3",
        "/new: banked (absent), fresh true",
        "/t: banked 1, fresh [1]",
    ]
    assert (
        e2.differences(0.0, -0.0)[0].describe()
        == "(whole file): banked 0.0, fresh -0.0 (abs 0, rel n/a)"
    )
    long = e2.differences({"k": "x" * 200}, {})[0].describe()
    assert long == '/k: banked "' + "x" * 56 + "..., fresh (absent)"
    lines = e2.describe_differences(e2.differences(list(range(25)), []), limit=3)
    assert lines == [
        "/0: banked 0, fresh (absent)",
        "/1: banked 1, fresh (absent)",
        "/2: banked 2, fresh (absent)",
        "and 22 more",
    ]


def test_board_analysis_with_nan_free_json(sandbox_repo: Path) -> None:
    trials, jobs = synthetic_trials(n_subs=2)
    frame, _ = e2.tb2_frame(trials, jobs)
    res = EvalResults.from_frame(frame[["model", "task", "run", "outcome", "status"]])
    out = e2.board_analysis(res, res, pooled={}, analysis_set="x")
    json.dumps(out, allow_nan=False)
    assert out["entries"][0]["pooled_score"] is None


def test_clean_and_rel(sandbox_repo: Path) -> None:
    assert e2._clean({"a": [float("nan"), 1.0, float("inf")], "b": (2,)}) == {
        "a": [None, 1.0, None],
        "b": [2],
    }
    assert e2.rel(sandbox_repo / "x" / "y") == "x/y"


def test_cli(
    sandbox_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[Any] = []
    monkeypatch.setattr(
        e2, "build_tb2", lambda raw: built.append(raw) or {"snapshot": "s", "sha256": "0" * 64}
    )
    assert cli.main(["build", "tb2", "/raw"]) == 0 and built == [Path("/raw")]
    assert cli.main(["analyze"]) == 0 and "adjacent pairs supported" in capsys.readouterr().out
    assert cli.main(["verify"]) == 0 and "E2-VERIFY: PASS" in capsys.readouterr().out
    assert cli.main(["--verify"]) == 0
    monkeypatch.setattr(report, "REPO", sandbox_repo)
    assert cli.main(["report"]) == 0 and "wrote" in capsys.readouterr().out
    assert cli.main([]) == 2
    (sandbox_repo / "artifacts" / "e2" / "tb2" / "results.json").write_text("{}")
    assert cli.main(["verify", "tb2"]) == 1
    out = capsys.readouterr().out
    named = [ln for ln in out.splitlines() if ln.startswith("    /")]
    assert len(named) == e2.MAX_SHOWN and re.search(r"^    and \d+ more$", out, re.M)
    assert out.splitlines()[-1] == "E2-VERIFY: FAIL 1 problems"
    (sandbox_repo / "artifacts" / "e2" / "tb2" / "results.json").write_text("[")
    assert cli.main(["verify", "tb2"]) == 1
    assert "the banked file is not valid JSON" in capsys.readouterr().out


def test_verify_cli_rederives_the_claims_on_artifacts_that_differ(
    sandbox_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    e2.analyze()
    path = sandbox_repo / "artifacts" / "e2" / "tb2" / "results.json"
    tree = json.loads(path.read_text())
    crit = tree["sets"]["primary"]["q2"]["critical_value"]

    def claim(cid: str, artifact: str, pointer: str, fmt: str, **extra: Any) -> dict[str, Any]:
        return {
            "id": cid,
            "artifact": f"artifacts/e2/{artifact}/results.json",
            "pointer": pointer,
            "format": fmt,
            "value": "0",
            "artifact_sha256": "0" * 64,
            **extra,
        }

    registry = {
        "schema": "noise-floor/claims/1",
        "generator": "tools/freshness.py",
        "claims": [
            claim("t.crit", "tb2", "/sets/primary/q2/critical_value", ".2f"),
            claim("t.entries", "tb2", "/sets/primary/n_entries", "d"),
            claim("t.pairs", "tb2", "/sets/primary/q1/pairs", "d", derive="len"),
            claim("t.gone", "tb2", "/sets/primary/nothing", "d"),
            claim("t.bad", "tb2", "/sets/primary/q1/pairs", "d", derive="count", where=[1]),
            claim("e.entries", "epoch-swebench", "/sets/primary/n_entries", "d"),
        ],
    }
    (sandbox_repo / "artifacts" / "claims.json").write_text(json.dumps(registry))
    nudged = crit * (1 + 1e-15)
    tree["sets"]["primary"]["q2"]["critical_value"] = nudged
    tree["sets"]["primary"]["n_entries"] = 4
    path.write_text(e2._canonical(tree))
    assert cli.main(["verify", "tb2"]) == 1
    out = capsys.readouterr().out.splitlines()
    gap = abs(crit - nudged)
    assert out[:3] == [
        "problem: tb2: recomputed results differ from the banked results.json",
        "    /sets/primary/n_entries: banked 4, fresh 3 (abs 1, rel 0.25)",
        f"    /sets/primary/q2/critical_value: banked {nudged!r}, fresh {crit!r} "
        f"(abs {gap:.2g}, rel {gap / nudged:.2g})",
    ]
    assert out[3:] == [
        f"claim t.crit: {crit:.2f} -> {crit:.2f} (unchanged)",
        "claim t.entries: 4 -> 3 (CHANGED)",
        "claim t.pairs: 2 -> 2 (unchanged)",
        "claim t.gone: (error: pointer '/sets/primary/nothing': no key 'nothing') -> "
        "(error: pointer '/sets/primary/nothing': no key 'nothing') (unchanged)",
        "claim t.bad: (error: the claim's pointer, where, field, or format has the wrong type) "
        "-> (error: the claim's pointer, where, field, or format has the wrong type) (unchanged)",
        "claims on the artifacts that differ: 4 unchanged, 1 CHANGED",
        "E2-VERIFY: FAIL 1 problems",
    ]
    # Without a usable registry or claimcheck the verdict is the same and says what it skipped.
    (sandbox_repo / "artifacts" / "claims.json").write_text("[")
    assert cli.main(["verify", "tb2"]) == 1
    assert "claims not compared: artifacts/claims.json: not valid JSON" in capsys.readouterr().out
    only_epoch = {**registry, "claims": registry["claims"][-1:]}
    (sandbox_repo / "artifacts" / "claims.json").write_text(json.dumps(only_epoch))
    assert cli.main(["verify", "tb2"]) == 1
    assert "no claim reads the artifacts that differ" in capsys.readouterr().out
    (sandbox_repo / "artifacts" / "claims.json").unlink()
    assert cli.main(["verify", "tb2"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == [
        "claims not compared: artifacts/claims.json does not exist",
        "E2-VERIFY: FAIL 1 problems",
    ]


def test_verify_cli_without_a_usable_claimcheck(
    sandbox_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whatever claimcheck lacks or raises, verify says so and its verdict is the last line."""
    e2.analyze()
    path = sandbox_repo / "artifacts" / "e2" / "tb2" / "results.json"
    path.write_text(path.read_text().replace('"n_entries": 3', '"n_entries": 4'))
    entry = {
        "id": "t.entries",
        "artifact": "artifacts/e2/tb2/results.json",
        "pointer": "/sets/primary/n_entries",
        "format": "d",
        "value": "3",
        "artifact_sha256": "0" * 64,
    }
    registry = {"schema": "noise-floor/claims/1", "generator": "g.py", "claims": [entry]}
    (sandbox_repo / "artifacts" / "claims.json").write_text(json.dumps(registry))
    copy = sandbox_repo / "tools" / "claimcheck.py"
    monkeypatch.setattr(claims, "CLAIMCHECK", copy)

    def last_two() -> list[str]:
        assert cli.main(["verify", "tb2"]) == 1
        return capsys.readouterr().out.splitlines()[-2:]

    assert last_two() == [
        "claims not compared: tools/claimcheck.py is not in this copy",
        "E2-VERIFY: FAIL 1 problems",
    ]
    real = (REPO / "tools" / "claimcheck.py").read_text()
    copy.parent.mkdir()
    copy.write_text(real.replace("def load_registry(", "def load_claims_registry("))
    assert last_two() == [
        "claims not compared: tools/claimcheck.py has no load_registry",
        "E2-VERIFY: FAIL 1 problems",
    ]
    copy.write_text(
        real + "\n\ndef resolve_pointer(doc, pointer):\n    raise RuntimeError('boom')\n"
    )
    assert last_two() == ["claims not compared: RuntimeError: boom", "E2-VERIFY: FAIL 1 problems"]
    copy.write_text(real)
    assert last_two() == [
        "claims on the artifacts that differ: 0 unchanged, 1 CHANGED",
        "E2-VERIFY: FAIL 1 problems",
    ]


def test_builds_from_raw_fetches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    monkeypatch.setattr(e2, "REPO", tmp_path)
    monkeypatch.setattr(e2, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(e2, "TB2_SNAPSHOT", tmp_path / "data" / "tb2")
    monkeypatch.setattr(e2, "EPOCH_SNAPSHOT", tmp_path / "data" / "epoch")
    raw = tmp_path / "raw-tb2"
    shutil.copytree(Path(__file__).parent / "fixtures" / "tb2" / "jobs", raw)
    for result in raw.glob("*/*.result.json"):
        cfg = result.with_name(result.name.replace(".result.json", ".config.json"))
        cfg.write_text(json.dumps({"datasets": [{"name": "terminal-bench", "version": "2.0"}]}))
    (raw / "fetch_manifest.json").write_text(
        json.dumps(
            {"revision": tb2.REVISION, "retrieved": "2026-11-04", "files": {}, "failures": []}
        )
    )
    monkeypatch.setattr(tb2, "list_submissions", lambda revision: ["A", "B"])
    man = e2.build_tb2(raw)
    assert man["submissions"] == ["A", "B"] and man["license"] == "Apache-2.0"
    assert (tmp_path / "data" / "tb2" / "trials.csv.gz").exists()
    trials, jobs = e2.tb2_tables()
    assert jobs["tb20"].all() and len(trials) > 0
    from test_epoch import fake_request_factory, make_archive, make_eval_zip

    rows = [
        {
            "Model version": "mx",
            "Logs": "https://logs.example/ok.eval",
            "id": "L1",
            "mean_score": "0.5",
            "Started at": "2026-06-01",
        }
    ]
    monkeypatch.setattr(
        epoch, "_request", fake_request_factory(make_eval_zip(), make_archive(rows))
    )
    eraw = tmp_path / "raw-epoch"
    manifest = epoch.fetch(eraw)
    (eraw / "fetch_manifest.json").write_text(json.dumps(manifest))
    eman = e2.build_epoch(eraw)
    assert eman["license"] == "CC-BY-4.0" and eman["snapshot"].endswith("samples.csv.gz")
    logs = e2.read_gz_csv(tmp_path / "data" / "epoch" / "logs.csv.gz")
    assert list(logs["entry"]) == ["mx [L1]"] and float(logs["published_mean_score"][0]) == 0.5
