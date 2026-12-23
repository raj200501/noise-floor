"""Registered claims, derived from JSON trees held in memory (REPRO-1, REPRO-3; D-052).

``tools/claimcheck.py`` derives each claim in ``artifacts/claims.json`` from its artifact file.
A reproduction check also holds a second tree that is not on disk (recomputed E2 results, or a
fresh run of the E0 cross-checks) and needs to know whether the number a document shows would
change. :func:`compare` derives each claim on an artifact from the banked tree and from the
fresh one with claimcheck's own pointer resolver, derivations, and formatter, so a check and
claimcheck cannot disagree about what a document shows. claimcheck is a script, not a module of
this package, so it is loaded by path; :class:`UnavailableError` says why the claims cannot
be compared when it or the registry is missing.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[2]
CLAIMCHECK = REPO / "tools" / "claimcheck.py"
# What this module uses from claimcheck. A copy that lacks one is reported, never half-used.
USED = ("REGISTRY", "ClaimError", "load_registry", "resolve_pointer", "derive", "format_value")


class UnavailableError(Exception):
    """The claims cannot be compared in this copy; the message says why."""


def load_claimcheck(path: Path | None = None) -> ModuleType:
    """``tools/claimcheck.py`` (or ``path``), loaded by path.

    Raises :class:`UnavailableError` when it is missing or lacks a name this module uses.
    """
    path = CLAIMCHECK if path is None else path
    if not path.is_file():
        raise UnavailableError("tools/claimcheck.py is not in this copy")
    name = "noisefloor_claims_claimcheck"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise UnavailableError(f"tools/claimcheck.py cannot be loaded from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    lacking = [attr for attr in USED if not hasattr(module, attr)]
    if lacking:
        raise UnavailableError(f"tools/claimcheck.py has no {', '.join(lacking)}")
    return module


@dataclass(frozen=True)
class Comparison:
    """One registered claim, derived from a banked tree and from a fresh one.

    ``banked`` and ``fresh`` are the document strings, or ``(error: <why>)`` where a tree could
    not give the claim a value; ``derived`` is False when either could not.
    """

    claim: str
    banked: str
    fresh: str
    derived: bool

    @property
    def changed(self) -> bool:
        """True when the two strings differ."""
        return self.banked != self.fresh

    def describe(self) -> str:
        """``claim <id>: <banked> -> <fresh> (unchanged|CHANGED)``."""
        status = "CHANGED" if self.changed else "unchanged"
        return f"claim {self.claim}: {self.banked} -> {self.fresh} ({status})"


def value(cc: ModuleType, tree: Any, claim: Mapping[str, Any]) -> tuple[str, bool]:
    """The document string a claim derives from ``tree``, and whether it could be derived.

    The steps of claimcheck's ``derive_claim``, on a tree in memory instead of a file. A claim
    that cannot be derived gives ``(error: <why>)`` and False.
    """
    pointer, where, fld, spec = (claim.get(k) for k in ("pointer", "where", "field", "format"))
    if not (
        isinstance(pointer, str | None)
        and isinstance(where, dict | None)
        and isinstance(fld, str | None)
        and isinstance(spec, str | None)
    ):
        return "(error: the claim's pointer, where, field, or format has the wrong type)", False
    try:
        found = cc.resolve_pointer(tree, pointer or "")
        if claim.get("derive") is not None:
            found = cc.derive(found, str(claim["derive"]), where, fld)
        return str(cc.format_value(found, spec)), True
    except cc.ClaimError as exc:
        return f"(error: {exc})", False


def compare(
    trees: Mapping[str, tuple[Any, Any]], root: Path | None = None, claimcheck: Path | None = None
) -> list[Comparison]:
    """Each registered claim on these artifacts, derived from their banked and fresh trees.

    ``trees`` maps an artifact's repository path, as ``artifacts/claims.json`` names it, to its
    (banked, fresh) trees. The registry is read under ``root`` (default: this repository), in
    its own order. Raises :class:`UnavailableError` when claimcheck or the registry cannot be
    used; anything else claimcheck raises propagates.
    """
    root = REPO if root is None else root
    cc = load_claimcheck(claimcheck)
    if not (root / cc.REGISTRY).is_file():
        raise UnavailableError(f"{cc.REGISTRY} does not exist")
    claims, problems = cc.load_registry(root, cc.REGISTRY)
    if problems and not claims:
        raise UnavailableError(str(problems[0]))
    out = []
    for cid, claim in claims.items():
        artifact = claim.get("artifact")
        if isinstance(artifact, str) and artifact in trees:
            (banked, b_ok), (fresh, f_ok) = (value(cc, tree, claim) for tree in trees[artifact])
            out.append(Comparison(str(cid), banked, fresh, b_ok and f_ok))
    return out
