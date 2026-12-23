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


def test_every_cli_subcommand_runs() -> None:
    # The CLI lists no command it cannot run (`report` was once listed and exited "not
    # implemented"); each listed subcommand has a handler.
    assert set(cli.SUBCOMMANDS) == set(cli.COMMANDS)


def test_cli_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        cli.main([])
