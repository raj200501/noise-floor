import dataclasses
import itertools
import json
import math
import re
from pathlib import Path

import pytest
from scipy import integrate

from noisefloor import demo
from noisefloor.synthetic import PlantedSpec, simulate

GOLDEN = Path(__file__).parent / "golden" / "demo.txt"
# A row of section 5's model table: planted rank, model, logit effect, rate, observed rank, order.
TABLE_ROW = re.compile(
    r"^ {3}\[synthetic\] +(\d+) +(\S+) +([+-]\d\.\d\d) +(\d\.\d{3}) +(\d+) +(same|differs) "
)
# A row of section 5's gap table: pair, planted gap, paired 95% CI, verdict, coverage.
NUM = r"[+-]\d\.\d{3}"
GAP_ROW = re.compile(
    rf"^ {{3}}\[synthetic\] (\S+) - (\S+) +({NUM}) +\[({NUM}), ({NUM})\] +"
    r"(resolved|not resolved|wrong sign) +(covers gap|misses gap)$"
)


def _planted_section(spec: PlantedSpec = demo.SPEC) -> list[str]:
    """Section 5 of the report and the closing line, with ``spec`` as the planted truth."""
    lines = demo.report(demo.load_fixture(), spec=spec)
    start = next(i for i, line in enumerate(lines) if line.startswith("5. Planted truth"))
    return lines[start:]


def _table(section: list[str]) -> list[tuple[str, ...]]:
    return [m.groups() for line in section if (m := TABLE_ROW.match(line))]


def _with_effect(model: str, effect: float) -> PlantedSpec:
    return dataclasses.replace(demo.SPEC, models={**demo.SPEC.models, model: effect})


def test_demo_matches_golden(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo.main([]) == 0
    assert capsys.readouterr().out == GOLDEN.read_text()


def test_fixture_is_reproducible_from_spec() -> None:
    regenerated = simulate(demo.SPEC, demo.SEED)
    committed = demo.load_fixture().frame
    assert len(regenerated) == len(committed)
    assert regenerated["outcome"].tolist() == committed["outcome"].tolist()
    assert regenerated["synthetic"].all()


def test_write_fixture_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "FIXTURE_DIR", tmp_path)
    monkeypatch.setattr(demo, "FIXTURE", tmp_path / "synthetic_results.csv")
    monkeypatch.setattr(demo, "MANIFEST", tmp_path / "MANIFEST.json")
    assert demo.main(["--write-fixture"]) == 0
    assert demo.load_fixture().models == list(demo.SPEC.models)
    (tmp_path / "synthetic_results.csv").write_text("tampered\n")
    with pytest.raises(SystemExit, match="hash mismatch"):
        demo.load_fixture()


def test_load_fixture_checks_the_planted_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "MANIFEST.json"
    monkeypatch.setattr(demo, "FIXTURE_DIR", tmp_path)
    monkeypatch.setattr(demo, "FIXTURE", tmp_path / "synthetic_results.csv")
    monkeypatch.setattr(demo, "MANIFEST", manifest_path)
    demo.write_fixture()
    written = json.loads(manifest_path.read_text())
    committed = json.loads(demo.REPO.joinpath("fixtures", "demo", "MANIFEST.json").read_text())
    assert (written["spec"], written["seed"]) == (committed["spec"], committed["seed"])
    for key, value in (("spec", {**written["spec"], "task_sd": 1.0}), ("seed", 1)):
        manifest_path.write_text(json.dumps({**written, key: value}))
        with pytest.raises(SystemExit, match="planted spec"):
            demo.load_fixture()


def test_manifest_records_factors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    factors = {"timeout": {"short": -1.0, "long": 0.5}}
    monkeypatch.setattr(demo, "FIXTURE_DIR", tmp_path)
    monkeypatch.setattr(demo, "FIXTURE", tmp_path / "synthetic_results.csv")
    monkeypatch.setattr(demo, "MANIFEST", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(demo, "SPEC", dataclasses.replace(demo.SPEC, n_tasks=3, factors=factors))
    demo.write_fixture()
    assert json.loads((tmp_path / "MANIFEST.json").read_text())["spec"]["factors"] == factors
    assert demo.load_fixture().models == list(demo.SPEC.models)


def test_planted_rates_integrate_the_generator_model() -> None:
    # Integrate over the task and model-by-task effects separately (as simulate draws them),
    # by adaptive quadrature, independently of the Gauss-Hermite rule in planted_rates.
    spec = demo.SPEC
    rates = demo.planted_rates(spec)
    assert list(rates) == list(spec.models)

    def phi(z: float) -> float:
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    for model, effect in spec.models.items():
        eta = spec.intercept + effect

        def integrand(v: float, u: float, eta: float = eta) -> float:
            logit = eta + spec.task_sd * u + spec.model_task_sd * v
            return phi(u) * phi(v) / (1 + math.exp(-logit))

        direct = integrate.dblquad(integrand, -9, 9, -9, 9, epsabs=1e-11, epsrel=1e-11)[0]
        assert rates[model] == pytest.approx(direct, abs=1e-9)


def test_planted_rates_without_spread_and_with_factors() -> None:
    spec = PlantedSpec(models={"a": 0.5, "b": -0.5}, n_tasks=1, intercept=0.2, task_sd=0.0)
    rates = demo.planted_rates(spec)
    assert rates["a"] == pytest.approx(1 / (1 + math.exp(-0.7)), abs=1e-12)
    assert rates["b"] == pytest.approx(1 / (1 + math.exp(0.3)), abs=1e-12)
    factored = dataclasses.replace(spec, factors={"f": {"lo": -1.0, "hi": 1.0}})
    expected = (1 / (1 + math.exp(0.3)) + 1 / (1 + math.exp(-1.7))) / 2
    assert demo.planted_rates(factored)["a"] == pytest.approx(expected, abs=1e-12)


def test_planted_truth_reports_the_reversal() -> None:
    section = _planted_section()
    rates = demo.planted_rates(demo.SPEC)
    planted = sorted(demo.SPEC.models, key=lambda m: -demo.SPEC.models[m])
    assert planted == ["synth-alpha", "synth-beta", "synth-gamma", "synth-delta"]
    assert _table(section) == [
        (str(i), m, f"{demo.SPEC.models[m]:+.2f}", f"{rates[m]:.3f}", seen, order)
        for i, (m, seen, order) in enumerate(
            [
                ("synth-alpha", "2", "differs"),
                ("synth-beta", "1", "differs"),
                ("synth-gamma", "3", "same"),
                ("synth-delta", "4", "same"),
            ],
            start=1,
        )
    ]
    text = "\n".join(section)
    assert "the observed leader synth-beta is not the planted leader synth-alpha" in text
    assert "their paired 95% CI includes 0: the data support neither order" in text
    gaps = [m.groups() for line in section if (m := GAP_ROW.match(line))]
    verdicts = ["not resolved", "not resolved", "resolved"]
    assert [(g[0], g[1], g[2], g[5], g[6]) for g in gaps] == [
        (a, b, f"{rates[a] - rates[b]:+.3f}", verdict, "covers gap")
        for (a, b), verdict in zip(itertools.pairwise(planted), verdicts, strict=True)
    ]
    assert section[-3].startswith(
        "   [synthetic] mde at 120 tasks, 3 runs for synth-alpha vs synth-beta: "
    )


def test_planted_order_comes_from_the_spec() -> None:
    spec = _with_effect("synth-delta", 0.9)
    rates = demo.planted_rates(spec)
    section = _planted_section(spec)
    table = _table(section)
    assert [row[1] for row in table] == ["synth-delta", "synth-alpha", "synth-beta", "synth-gamma"]
    assert [row[3] for row in table] == [f"{rates[row[1]]:.3f}" for row in table]
    text = "\n".join(section)
    assert "the observed leader synth-beta is not the planted leader synth-delta" in text
    assert "their paired 95% CI excludes 0: the data support synth-beta over synth-delta" in text


def test_leader_line_differs_only_when_the_leaders_differ() -> None:
    section = _planted_section(_with_effect("synth-beta", 0.7))
    text = "\n".join(section)
    assert "in this draw the observed leader synth-beta is the planted leader" in text
    assert "is not the planted leader" not in text
    assert not any(line.startswith("   [synthetic] their paired 95% CI") for line in section)
    assert "is not the planted leader" in "\n".join(_planted_section())


@pytest.mark.parametrize(
    "spec",
    [demo.SPEC, _with_effect("synth-delta", 0.9), _with_effect("synth-beta", 0.7)],
    ids=["demo", "delta-first", "beta-first"],
)
def test_every_planted_truth_line_is_labeled_synthetic(spec: PlantedSpec) -> None:
    section = _planted_section(spec)
    assert section[-1] == (
        "Every number above comes from the synthetic fixture and its planted spec; "
        "no model was called."
    )
    for line in section:
        assert not line.strip() or "synthetic" in line.lower(), line


def test_report_rejects_a_spec_with_other_models() -> None:
    other = PlantedSpec(models={"synth-alpha": 0.1, "synth-omega": 0.0}, n_tasks=1)
    with pytest.raises(ValueError, match="different models"):
        demo.report(demo.load_fixture(), spec=other)


def test_simulate_factors_and_validation() -> None:
    spec = PlantedSpec(
        models={"m": 0.0}, n_tasks=2, runs=2, factors={"timeout": {"short": -1.0, "long": 0.5}}
    )
    frame = simulate(spec, seed=1)
    assert len(frame) == 2 * 2 * 2 and set(frame["timeout"]) == {"short", "long"}
    assert frame["run"].is_unique is False  # run labels repeat across tasks
    assert frame.groupby(["task", "run"]).size().max() == 1
    for bad in (
        {"models": {}, "n_tasks": 1},
        {"models": {"m": 0.0}, "n_tasks": 0},
        {"models": {"m": 0.0}, "n_tasks": 1, "task_sd": -1.0},
        {"models": {"m": 0.0}, "n_tasks": 1, "factors": {"f": {}}},
    ):
        with pytest.raises(ValueError):
            PlantedSpec(**bad)  # type: ignore[arg-type]  # deliberately partial kwargs
