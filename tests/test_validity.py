import warnings
from collections.abc import Callable
from pathlib import Path

import pytest

from evalstats import paired_difference, score_interval, validity
from noisefloor import e0_validity
from synth import make_results


def test_unsupported_cells_come_from_the_data_file() -> None:
    rules = validity.unsupported_rules()
    assert set(rules) == set(validity.UNSUPPORTED_CELLS)
    for rule in rules.values():
        assert {"function", "method", "max_tasks", "coverage", "nominal", "alternative"} <= set(
            rule
        )


def test_warning_for_matching_small_design(monkeypatch: pytest.MonkeyPatch) -> None:
    rule = {
        "function": "paired_difference",
        "method": "bootstrap",
        "max_tasks": 20,
        "coverage": 0.9,
        "nominal": 0.95,
        "alternative": "method='cluster_t'",
    }
    monkeypatch.setattr(validity, "_DATA", {"unsupported": {"X-cell": rule}})
    small = make_results(n_tasks=15)
    with pytest.warns(validity.UnsupportedDesignWarning, match="X-cell"):
        paired_difference(small, "a", "b", method="bootstrap", n_boot=200, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        paired_difference(small, "a", "b")  # cluster_t: no warning
        paired_difference(
            make_results(n_tasks=40), "a", "b", method="bootstrap", n_boot=200, seed=0
        )  # larger than the failing design
        score_interval(small, "a", method="bootstrap", n_boot=200, seed=0)
    assert validity.check("paired_difference", "bca", 5) == []


def test_generator_applies_the_g5_rule() -> None:
    coverage = {
        "prereg": "prereg/0003-x.md",
        "cells": [
            {
                "cell": "ok",
                "method": "score_interval",
                "interval_type": "cluster_t",
                "nominal": 0.95,
                "replicates": 2000,
                "covered": 1900,
                "params": {"n_tasks": 30},
            },
            {
                "cell": "bad",
                "method": "paired_difference",
                "interval_type": "bootstrap",
                "nominal": 0.95,
                "replicates": 500,
                "covered": 440,
                "params": {"n_tasks": 20},
            },
        ],
    }
    data, headline = e0_validity.build(coverage, {"e1 thing": "G-1"})
    assert list(data["unsupported"]) == ["bad"]
    assert data["unsupported"]["bad"]["function"] == "paired_difference"
    assert "G-1" in headline["cells"] and headline["prereg"] == "prereg/0003-x.md"
    assert e0_validity.passes(1900, 2000, 0.95) and not e0_validity.passes(440, 500, 0.95)


def test_amendment_headlines(tmp_path: Path) -> None:
    amend = tmp_path / "prereg" / "0009-x.md"
    amend.parent.mkdir()
    amend.write_text('# x\n\n```json headline\n{"e1 task variance": "G-e1-task"}\n```\n')
    plain = tmp_path / "prereg" / "0010-y.md"
    plain.write_text("# no headline block\n")
    coverage = {"amendments": ["prereg/0009-x.md", "prereg/0010-y.md"]}
    found = e0_validity.amendment_headlines(coverage, tmp_path)
    assert found == {"e1 task variance": "G-e1-task"}
    assert e0_validity.amendment_headlines({}, tmp_path) == {}


def test_load_coverage_merges_amendment_artifacts(tmp_path: Path) -> None:
    import json

    base = {"prereg": "prereg/0003-x.md", "amendments": [], "cells": [{"cell": "A"}]}
    part = {"prereg": "prereg/0005-y.md", "amends": "prereg/0003-x.md", "cells": [{"cell": "B"}]}
    (tmp_path / "coverage.json").write_text(json.dumps(base))
    (tmp_path / "coverage-0005.json").write_text(json.dumps(part))
    merged = e0_validity.load_coverage(tmp_path)
    assert merged["prereg"] == "prereg/0003-x.md"
    assert merged["amendments"] == ["prereg/0005-y.md"]
    assert [c["cell"] for c in merged["cells"]] == ["A", "B"]


def _rule(function: str, method: str) -> dict:
    return {
        "function": function,
        "method": method,
        "max_tasks": 1000,
        "coverage": 0.8,
        "nominal": 0.95,
        "alternative": "more tasks",
    }


def test_every_e0_function_warns_on_a_matching_failing_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each function an E0 cell maps to (e0_validity.FUNCTIONS) checks validity (G5)."""
    import numpy as np
    import pandas as pd

    from evalstats import EvalResults, contrast_difference, policy_bounds, rank_confidence
    from evalstats.intervals import cluster_robust_mean

    def expect(function: str, method: str, call: Callable[[], object]) -> None:
        monkeypatch.setattr(validity, "_DATA", {"unsupported": {"X": _rule(function, method)}})
        with pytest.warns(validity.UnsupportedDesignWarning, match="E0 cell X"):
            call()

    data = make_results(n_tasks=12, models=("a", "b", "c"), p=(0.6, 0.5, 0.4))
    expect("score_interval", "cluster_t", lambda: score_interval(data, "a"))
    expect("paired_difference", "cluster_t", lambda: paired_difference(data, "a", "b"))
    expect(
        "contrast_difference",
        "cluster_t",
        lambda: contrast_difference(
            make_results(n_tasks=12, models=("w", "x", "y", "z"), p=(0.6, 0.5, 0.4, 0.3)),
            "w",
            "x",
            "y",
            "z",
        ),
    )
    expect("rank_confidence", "bootstrap_max_t", lambda: rank_confidence(data, n_boot=50, seed=1))
    expect(
        "cluster_robust_mean",
        "cluster_robust",
        lambda: cluster_robust_mean(np.array([0.0, 1.0, 1.0, 0.0]), np.array([1, 1, 2, 2])),
    )
    frame = data.frame.assign(status=["ok", "timeout"] * (len(data.frame) // 2))
    expect(
        "policy_bounds",
        "imbens_manski",
        lambda: policy_bounds(EvalResults.from_frame(pd.DataFrame(frame))),
    )
    assert set(e0_validity.FUNCTIONS.values()) == {
        "score_interval",
        "paired_difference",
        "contrast_difference",
        "cluster_robust_mean",
        "rank_confidence",
        "policy_bounds",
        "decompose",
        "replicate_mdes",
    }


def test_decompose_and_mde_labels_match_the_e0_glmm_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evalstats import glmm

    seen: list = []
    monkeypatch.setattr(validity, "check", lambda f, m, n: seen.append((f, m, n)) or [])
    frame = make_results(n_tasks=7).frame
    glmm._check_validity(frame, ("harness",), "jackknife", "plugin", "task")
    assert seen == [
        ("decompose", "parametric_bootstrap", 7),
        ("decompose", "glmm_task_jackknife", 7),
        ("decompose", "glmm_plugin_share", 7),
    ]
    seen.clear()
    glmm._check_validity(frame, (), "box", "percentile", "task")
    assert seen == [("decompose", "parametric_bootstrap", 7)]


def test_the_validity_outputs_are_rebuilt_from_the_banked_coverage(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    cell = {
        "cell": "X",
        "method": "score_interval",
        "interval_type": "cluster_t",
        "nominal": 0.95,
        "replicates": 100,
        "covered": 80,
        "params": {"n_tasks": 10},
    }
    (tmp_path / "coverage.json").write_text(json.dumps({"prereg": "p", "cells": [cell]}))
    monkeypatch.setattr(e0_validity, "VALIDITY", tmp_path / "validity.json")
    monkeypatch.setattr(e0_validity, "HEADLINE", tmp_path / "headline_cells.json")
    assert e0_validity.stale(tmp_path) == [
        tmp_path / "validity.json",
        tmp_path / "headline_cells.json",
    ]
    for path, content in e0_validity.outputs(tmp_path).items():
        path.write_text(content)
    assert e0_validity.stale(tmp_path) == []
    assert "X" in json.loads((tmp_path / "validity.json").read_text())["unsupported"]
    # The committed file in the repository is what the banked coverage gives.
    monkeypatch.undo()
    assert e0_validity.stale() == []


def test_banking_outputs_on_the_frozen_0005_grid(tmp_path: Path) -> None:
    """e0_validity on prereg 0005's frozen grid, with made-up counts (no raw rows are read).

    Every cell passing leaves part 1's list of failing cells as it is and adds 0005's
    headline cells; one failing cell of each kind is listed with its function and design.
    """
    import json
    import shutil

    from noisefloor.preregs import prereg_block

    p5 = e0_validity.REPO / "prereg/0005-e0-glmm-cells.md"
    grid = prereg_block(p5, "e0-grid")
    part1 = tmp_path / "part1"
    part1.mkdir()
    shutil.copy(e0_validity.COVERAGE, part1 / "coverage.json")
    shutil.copy(e0_validity.COVERAGE, tmp_path / "coverage.json")

    def outputs(failing: str | None) -> dict[str, dict[str, object]]:
        cells = [
            {**c, "covered": c["replicates"] * (4 if c["cell"] == failing else 5) // 5}
            for c in grid
        ]
        art = {"prereg": "prereg/0005-e0-glmm-cells.md", "cells": cells}
        (tmp_path / "coverage-0005.json").write_text(json.dumps(art))
        return {p.name: json.loads(t) for p, t in e0_validity.outputs(tmp_path).items()}

    base = {p.name: json.loads(t) for p, t in e0_validity.outputs(part1).items()}
    clean = outputs(None)
    assert clean["validity.json"] == base["validity.json"]
    added = set(prereg_block(p5, "headline").values())
    assert (
        set(clean["headline_cells.json"]["cells"])
        == set(base["headline_cells.json"]["cells"]) | added
    )
    kinds = {(c["method"], c["interval_type"]): c for c in grid}
    for cell in kinds.values():
        listed = outputs(cell["cell"])["validity.json"]["unsupported"]
        assert listed[cell["cell"]]["function"] == e0_validity.FUNCTIONS[cell["method"]]
        assert listed[cell["cell"]]["max_tasks"] == cell["params"]["n_tasks"]
        assert set(listed) == set(base["validity.json"]["unsupported"]) | {cell["cell"]}


P5 = "prereg/0005-e0-glmm-cells.md"
NO_ALTERNATIVE = "no validated alternative at this design"


def _cells(*ids: str, failing: set[str]) -> list[dict]:
    """Cells of the frozen grids (prereg 0003's banked cells, then 0005's grid) with synthetic
    counts: every listed cell covers all its replicates except the failing ones (80%)."""
    import json

    from noisefloor.preregs import prereg_block

    part1 = json.loads(e0_validity.COVERAGE.read_text())["cells"]
    grid = {c["cell"]: c for c in [*part1, *prereg_block(e0_validity.REPO / P5, "e0-grid")]}
    return [
        {**grid[i], "covered": grid[i]["replicates"] * (4 if i in failing else 5) // 5} for i in ids
    ]


def _alternatives(cells: list[dict], designs: dict | None = None) -> dict[str, str]:
    data, _ = e0_validity.build({"prereg": "p", "cells": cells}, None, designs)
    return {cell: rule["alternative"] for cell, rule in data["unsupported"].items()}


def _assert_trigger_is_the_frozen_rule(
    cells: list[dict], data: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each listed cell keeps prereg 0005's rule: its function warns with its interval type on
    at most its task count, and only the alternative text is new (no other field)."""
    monkeypatch.setattr(validity, "_DATA", data)
    by_id = {c["cell"]: c for c in cells}
    for cid, rule in data["unsupported"].items():
        cell = by_id[cid]
        frozen = {
            "function": e0_validity.FUNCTIONS[cell["method"]],
            "method": cell["interval_type"],
            "max_tasks": cell["params"]["n_tasks"],
            "coverage": cell["covered"] / cell["replicates"],
            "nominal": cell["nominal"],
        }
        assert {k: v for k, v in rule.items() if k != "alternative"} == frozen
        assert "another method" not in rule["alternative"]
        n = int(rule["max_tasks"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tasks in (1, n - 1, n, n + 1, 10 * n):
                hits = validity.check(rule["function"], rule["method"], tasks)
                assert (cid in hits) == (tasks <= n), (cid, tasks)


def test_a_failing_cell_names_a_method_that_passed_at_its_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S-c-t at the ceiling names cluster_wilson when the Wilson cell of the same design passed,
    and more tasks otherwise; the cell's runs per task and logit intercept follow (CODE-05)."""
    design = "2 runs per task, logit intercept 4.5"
    cells = _cells("S-c-t-i45", "S-c-w-i45", "S-c-w-i35", failing={"S-c-t-i45"})
    assert _alternatives(cells) == {
        "S-c-t-i45": f"method='cluster_wilson' (E0 cell S-c-w-i45 passed at this design: {design})"
    }
    # A Wilson cell that passed at another intercept is not this design.
    cells = _cells("S-c-t-i45", "S-c-w-i35", failing={"S-c-t-i45"})
    assert _alternatives(cells) == {"S-c-t-i45": f"more tasks ({NO_ALTERNATIVE}: {design})"}
    cells = _cells("S-c-t-i45", "S-c-w-i45", failing={"S-c-t-i45", "S-c-w-i45"})
    assert _alternatives(cells) == {
        "S-c-t-i45": f"more tasks ({NO_ALTERNATIVE}: {design})",
        "S-c-w-i45": f"not to rely on the nominal level ({NO_ALTERNATIVE}: {design})",
    }
    cells = _cells("S-c-t-i35", "S-c-w-i35", failing={"S-c-w-i35"})
    assert _alternatives(cells) == {
        "S-c-w-i35": "method='cluster_t' (E0 cell S-c-t-i35 passed at this design: "
        "2 runs per task, logit intercept 3.5)"
    }
    # The library prints it through the pinned message format, and the trigger is the frozen one.
    cells = _cells("S-c-t-i45", "S-c-w-i45", failing={"S-c-t-i45"})
    data, _ = e0_validity.build({"prereg": "p", "cells": cells})
    _assert_trigger_is_the_frozen_rule(cells, data, monkeypatch)
    with pytest.warns(validity.UnsupportedDesignWarning) as seen:
        score_interval(make_results(n_tasks=25), "a")
    [message] = [str(w.message) for w in seen if w.category is validity.UnsupportedDesignWarning]
    assert message.startswith("score_interval(method='cluster_t') under-covered in simulation")
    assert message.endswith(
        f"; prefer method='cluster_wilson' (E0 cell S-c-w-i45 passed at this design: {design})"
    )


def test_paired_wilson_and_bound_cells_name_their_own_alternatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mover_wilson and imbens_manski cells never fall back to 'another method' (CODE-05).

    The paired cells add an effect to their first side, so their intercept is a reference level;
    the bound cell's model sits at its own intercept."""
    ids = ("P-c-w-i45-e04", "P-cl-w-im30-e60", "B-e1-any-a04")
    cells = _cells(*ids, failing=set(ids))
    assert _alternatives(cells) == {
        "P-c-w-i45-e04": "not to rely on the nominal level "
        f"({NO_ALTERNATIVE}: 1 run per task on each side, reference logit intercept 4.5)",
        "P-cl-w-im30-e60": "not to rely on the nominal level "
        f"({NO_ALTERNATIVE}: 1 run per task against 4, reference logit intercept -3)",
        "B-e1-any-a04": "more tasks, or read the bounds without their interval "
        f"({NO_ALTERNATIVE}: 16 runs per task, logit intercept 0)",
    }
    data, _ = e0_validity.build({"prereg": "p", "cells": cells})
    _assert_trigger_is_the_frozen_rule(cells, data, monkeypatch)
    # A paired cluster_t cell names mover_wilson when a mover_wilson cell of its design passed
    # (no frozen grid has such a pair, so this one is made up from P-c-w-i45-e04's design).
    wilson = _cells("P-c-w-i45-e04", failing=set())[0]
    t = {**wilson, "cell": "P-c-t-made-up", "interval_type": "cluster_t", "covered": 1600}
    assert _alternatives([t, wilson]) == {
        "P-c-t-made-up": "method='mover_wilson' (E0 cell P-c-w-i45-e04 passed at this design: "
        "1 run per task on each side, reference logit intercept 4.5)"
    }
    assert _alternatives([t]) == {
        "P-c-t-made-up": "more tasks "
        f"({NO_ALTERNATIVE}: 1 run per task on each side, reference logit intercept 4.5)"
    }


def test_grouped_cells_take_runs_and_intercept_from_their_recovery_config(
    tmp_path: Path,
) -> None:
    designs = e0_validity.amendment_designs({"amendments": [P5]})
    assert designs["G-e1-task"] == designs["L-lo2-score-m0"] == {"runs": 16, "intercept": 0.0}
    assert "S-c-w-i45" not in designs and e0_validity.amendment_designs({}) == {}
    ids = (
        "L-lo2-score-m0",
        "L-hi-harness-m2",
        "L-lo-hdiff-m0-m1",
        "L-mid-pair-m0-m1",
        "G-e1-day",
        "M-e1-T20-k1",
    )
    cells = _cells(*ids, failing=set(ids))
    # The grouped cells add their models' effects and the factor, day, and block effects to the
    # planted intercept, so it is a reference level.
    grouped = "16 runs per task and model, reference logit intercept"
    assert _alternatives(cells, designs) == {
        "L-lo2-score-m0": f"more tasks ({NO_ALTERNATIVE}: {grouped} -3)",
        # The local arm's contrasts use one harness level's runs on each side, half of each
        # model's 16 runs per task (test_local_arm_notes_count_the_runs_each_side_uses).
        "L-hi-harness-m2": f"more tasks ({NO_ALTERNATIVE}: 8 runs per task at each harness "
        "level of one model, reference logit intercept 1.5)",
        "L-lo-hdiff-m0-m1": f"more tasks ({NO_ALTERNATIVE}: 8 runs per task at each harness "
        "level of each model, reference logit intercept -1.5)",
        "L-mid-pair-m0-m1": f"more tasks ({NO_ALTERNATIVE}: 8 harness level 0 runs per task "
        "and model, reference logit intercept 0)",
        "G-e1-day": f"not to rely on the nominal level ({NO_ALTERNATIVE}: {grouped} 0)",
        "M-e1-T20-k1": f"not to rely on the nominal level ({NO_ALTERNATIVE}: {grouped} 0)",
    }
    # Without the config, the note gives what the cell's own parameters hold.
    alone = _cells("L-lo2-score-m0", "L-hi-harness-m2", "L-mid-pair-m0-m1", failing=set(ids))
    assert _alternatives(alone) == {
        "L-lo2-score-m0": f"more tasks ({NO_ALTERNATIVE}: reference logit intercept -3)",
        "L-hi-harness-m2": f"more tasks ({NO_ALTERNATIVE}: reference logit intercept 1.5)",
        "L-mid-pair-m0-m1": f"more tasks ({NO_ALTERNATIVE})",
    }
    # A function without a method argument names a passing interval type by its E0 label
    # (no frozen grid has one; this GLMM cell is made up from G-e1-day's design).
    day = _cells("G-e1-day", failing={"G-e1-day"})[0]
    other = {**day, "cell": "G-e1-day-made-up", "interval_type": "glmm_box", "covered": 500}
    assert _alternatives([day, other], designs) == {
        "G-e1-day": "the glmm_box interval (E0 cell G-e1-day-made-up passed at this design: "
        f"{grouped} 0)"
    }
    # An amendment with a recovery config but no E0 grid adds no grouped cells.
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "0009-x.md").write_text(
        '# x\n\n```json recovery-config\n{"design": {}, "planted": {}}\n```\n'
    )
    assert e0_validity.amendment_designs({"amendments": ["prereg/0009-x.md"]}, tmp_path) == {}


def test_local_arm_notes_count_the_runs_each_side_uses() -> None:
    """Each local-arm cell's note gives the runs per task on each side of its interval
    (noisefloor.recovery.local_intervals): all of a model's runs for a score, one harness level's
    runs for the harness, hdiff, and pair contrasts. The counts come from one dataset simulated
    with prereg 0005's recovery config (synthetic; fewer tasks, to keep the test fast)."""
    from dataclasses import replace

    from noisefloor import recovery
    from noisefloor.preregs import prereg_block

    p5 = e0_validity.REPO / P5
    design, planted, _ = recovery.config_from(prereg_block(p5, "recovery-config"))
    data = recovery.simulate(replace(design, n_tasks=6), planted, seed=0)
    assert bool(data["synthetic"].all())
    by_level = set(data.groupby(["model", "task", "harness"]).size())
    counts = {
        "score": set(data.groupby(["model", "task"]).size()),  # all of a model's runs
        "harness": by_level,  # harness level 1 against level 0 within one model
        "hdiff": by_level,  # the four groups of two models at two harness levels
        "pair": set(data[data["harness"] == "0"].groupby(["model", "task"]).size()),
    }
    assert counts == {"score": {16}, "harness": {8}, "hdiff": {8}, "pair": {8}}
    designs = e0_validity.amendment_designs({"amendments": [P5]})
    local = [c for c in prereg_block(p5, "e0-grid") if c["params"].get("analysis") == "local"]
    assert len(local) == 72
    for cell in local:
        [runs] = counts[str(cell["params"]["component"]).split(":")[0]]
        note = e0_validity.design_note(cell, designs[cell["cell"]])
        assert note.startswith(f"{runs} "), (cell["cell"], note)


def test_the_note_calls_the_intercept_a_reference_where_effects_are_added() -> None:
    """'logit intercept X': every simulated run's fixed part is X. 'reference logit intercept X':
    the cell's simulator adds planted effects to X (a model's or side's effect, the within-tier
    timeout shift, or the grouped cells' model, factor, day, and block effects), so its runs'
    success rates differ from what X alone gives."""
    designs = e0_validity.amendment_designs({"amendments": [P5]})
    own = ("S-c-t-i45", "S-small-t", "C-small", "B-e1-any-a04", "P-c-w-i35-e00", "P-tb2-null-t")
    reference = (
        "P-small-t",
        "P-cw-w-i35-e00",
        "P-cl-w-im30-e60",
        "R-small-sim",
        "S-r-w-i00",
        "L-mid-score-m0",
        "G-e1-day",
        "H-het-day",
    )
    for cell in _cells(*own, *reference, failing=set()):
        note = e0_validity.design_note(cell, designs.get(cell["cell"]))
        said = note.split(", ")[-1].rsplit(" ", 1)[0]
        expected = "reference logit intercept" if cell["cell"] in reference else "logit intercept"
        assert said == expected, (cell["cell"], note)


def test_no_failing_cell_of_either_grid_names_another_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every cell of part 1 and of prereg 0005's frozen grid failing at once (synthetic counts):
    each keeps its frozen trigger, and each alternative is the remedy of its kind."""
    import json

    from noisefloor.preregs import prereg_block

    part1 = json.loads(e0_validity.COVERAGE.read_text())["cells"]
    grid = prereg_block(e0_validity.REPO / P5, "e0-grid")
    ids = [c["cell"] for c in [*part1, *grid]]
    cells = _cells(*ids, failing=set(ids))
    designs = e0_validity.amendment_designs({"amendments": [P5]})
    data, _ = e0_validity.build({"prereg": "p", "cells": cells}, None, designs)
    assert set(data["unsupported"]) == set(ids)
    _assert_trigger_is_the_frozen_rule(cells, data, monkeypatch)
    remedies: dict[tuple[str, str], set[str]] = {}
    for cell in cells:
        text = data["unsupported"][cell["cell"]]["alternative"]
        assert f"({NO_ALTERNATIVE}" in text and "another method" not in text
        assert "logit intercept" in text  # every frozen cell's note gives its intercept
        remedies.setdefault((cell["method"], cell["interval_type"]), set()).add(text.split(" (")[0])
    more, bounds, none = (
        "more tasks",
        "more tasks, or read the bounds without their interval",
        "not to rely on the nominal level",
    )
    assert remedies == {
        ("score_interval", "cluster_t"): {more},
        ("score_interval", "bootstrap"): {more},
        ("score_interval", "bca"): {more},
        ("score_interval", "cluster_wilson"): {none},
        ("paired_difference", "cluster_t"): {more},
        ("paired_difference", "bootstrap"): {more},
        ("paired_difference", "mover_wilson"): {none},
        ("contrast_difference", "cluster_t"): {more},
        ("cluster_robust_mean", "cluster_robust"): {more},
        ("rank_simultaneous", "bootstrap_max_t"): {none},
        ("rank_marginal", "bootstrap_max_t"): {none},
        ("bounded_score", "imbens_manski"): {bounds},
        ("sampling_discordance", "cluster_wilson"): {none},
        ("glmm_component", "parametric_bootstrap"): {none},
        ("glmm_component", "glmm_task_jackknife"): {none},
        ("glmm_component", "glmm_plugin_share"): {none},
        ("glmm_mde", "parametric_bootstrap"): {none},
    }


def test_part_one_keeps_its_alternative_text() -> None:
    """D-054 item 1: regenerating from the banked part 1 cells changes nothing. P-small-boot's
    cluster_t cell of the same design passed, and part 1's text for it stays as committed."""
    data, _ = e0_validity.build(e0_validity.load_coverage())
    assert data["unsupported"]["P-small-boot"]["alternative"] == "method='cluster_t'"
    # A resampling cell whose cluster_t cell also failed gets the general text instead.
    cells = _cells("P-small-boot", "P-small-t", failing={"P-small-boot", "P-small-t"})
    assert _alternatives(cells)["P-small-boot"] == (
        f"more tasks ({NO_ALTERNATIVE}: 1 run per task on each side, reference logit intercept 0)"
    )
    # With two passing cells at the design, the text names one: cluster_t first, then by name.
    ids = ("S-small-t", "S-small-boot", "S-small-bca")
    assert _alternatives(_cells(*ids, failing={"S-small-t"})) == {
        "S-small-t": "method='bca' (E0 cell S-small-bca passed at this design: "
        "1 run per task, logit intercept 0)"
    }
    assert _alternatives(_cells(*ids, failing={"S-small-bca"})) == {
        "S-small-bca": "method='cluster_t'"
    }


def _temporary_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, covered: int) -> Path:
    import json

    cell = {
        "cell": "X",
        "method": "score_interval",
        "interval_type": "cluster_t",
        "nominal": 0.95,
        "replicates": 100,
        "covered": covered,
        "params": {"n_tasks": 10, "runs": 1, "intercept": 0.0},
    }
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({"prereg": "p", "cells": [cell]}))
    monkeypatch.setattr(e0_validity, "COVERAGE", coverage)
    monkeypatch.setattr(e0_validity, "VALIDITY", tmp_path / "validity.json")
    monkeypatch.setattr(e0_validity, "HEADLINE", tmp_path / "headline_cells.json")
    return coverage


def test_check_writes_nothing_and_fails_when_an_output_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--check`` (REPRO-3): exit 0 when both outputs are current, 1 naming each stale one."""
    written = (tmp_path / "validity.json", tmp_path / "headline_cells.json")
    _temporary_root(tmp_path, monkeypatch, covered=80)
    assert e0_validity.main(["--check"]) == 1  # neither output exists yet
    assert not any(p.exists() for p in written)
    assert e0_validity.main([]) == 0
    before = [p.read_text() for p in written]
    capsys.readouterr()
    assert e0_validity.main(["--check"]) == 0
    assert "current" in capsys.readouterr().out
    _temporary_root(tmp_path, monkeypatch, covered=95)  # the banked cell now passes
    assert e0_validity.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert str(written[0]) in out
    assert str(written[1]) not in out  # the headline map does not depend on the count
    assert [p.read_text() for p in written] == before


def test_help_prints_usage_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--help`` (REPRO-9) used to rewrite both outputs; now it only prints usage."""
    _temporary_root(tmp_path, monkeypatch, covered=80)
    with pytest.raises(SystemExit) as stop:
        e0_validity.main(["--help"])
    assert stop.value.code == 0
    assert "--check" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["coverage.json"]
