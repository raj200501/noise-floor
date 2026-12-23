import importlib
import inspect
import pkgutil

import pytest

import evalstats
import noisefloor
from evalstats import cli


def test_versions_and_exports() -> None:
    assert isinstance(evalstats.__version__, str)
    assert isinstance(noisefloor.__version__, str)
    for name in evalstats.__all__:
        assert hasattr(evalstats, name)


def test_error_and_warning_classes_are_exported() -> None:
    # Callers catch these without importing private modules (CODE-07).
    from evalstats import glmm, rank, validity

    assert evalstats.FitFailedError is glmm.FitFailedError
    assert evalstats.UnsupportedDesignWarning is validity.UnsupportedDesignWarning
    assert {"FitFailedError", "UnsupportedDesignWarning"} <= set(evalstats.__all__)
    assert evalstats.rank_confidence is rank.rank_confidence  # no existing name is rebound


def test_new_modules_export_their_names_without_rebinding_a_module() -> None:
    submodules = {m.name for m in pkgutil.iter_modules(evalstats.__path__)}
    assert not submodules & set(evalstats.__all__)  # no export may shadow a submodule
    assert evalstats.__all__ == sorted(set(evalstats.__all__))
    for name in ("gate", "passk", "plan", "rank_studentized", "multiplicity", "readers"):
        assert inspect.ismodule(getattr(evalstats, name)), name
    assert callable(evalstats.gate.gate)  # the function stays in its module
    exports = {
        "gate": (
            "GateResult",
            "GateRow",
            "GateUsageError",
            "MissingTasksWarning",
            "exit_code_for",
            "render_gate",
        ),
        "multiplicity": ("holm",),
        "passk": (
            "KComparison",
            "KScore",
            "NearBoundaryWarning",
            "TaskEstimates",
            "paired_k",
            "pass_at_k",
            "pass_hat_k",
            "task_estimates",
            "task_pass_at_k",
            "task_pass_hat_k",
        ),
        "plan": (
            "Allocation",
            "SimulatedPower",
            "allocate",
            "mde_t",
            "power_t",
            "simulate_power",
            "tasks_needed_t",
        ),
        "rank_studentized": ("rank_confidence_studentized",),
        "readers": ("concat",),
    }
    for module_name, names in exports.items():
        module = importlib.import_module(f"evalstats.{module_name}")
        for name in names:
            assert name in evalstats.__all__, name
            assert getattr(evalstats, name) is getattr(module, name), name
    from evalstats import rank

    assert evalstats.rank_confidence is rank.rank_confidence  # D-051: never rebound


def test_every_cli_subcommand_runs() -> None:
    # The CLI lists no command it cannot run (`report` was once listed and exited "not
    # implemented"); each listed subcommand has a handler.
    assert set(cli.SUBCOMMANDS) == set(cli.COMMANDS)


def test_cli_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        cli.main([])


def test_python_dash_m_evalstats_runs_the_cli() -> None:
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-m", "evalstats", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.startswith("evalstats ")
