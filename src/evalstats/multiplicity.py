"""Adjusted p-values for a family of tests.

:func:`holm` gives Holm's step-down adjusted p-values. Rejecting every hypothesis whose
adjusted p-value is below ``alpha`` keeps the family-wise error rate (the chance of one or
more false rejections) at or below ``alpha`` whatever the dependence between the tests.
"""

from __future__ import annotations

from collections.abc import Sequence


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order.

    With the ``m`` p-values sorted, ``p_(1) <= ... <= p_(m)``, the adjusted value of
    ``p_(j)`` is the largest of ``min(1, (m - k + 1) * p_(k))`` over ``k <= j``, so adjusted
    values never decrease along the sorted order and tied p-values get the same adjusted value.
    Every p-value must be a number in [0, 1] (a NaN raises ``ValueError``); an empty input gives
    an empty list.
    """
    values = [float(p) for p in p_values]
    for p in values:
        if not 0.0 <= p <= 1.0:  # also false for NaN
            raise ValueError(f"p-values must be numbers in [0, 1], got {p}")
    m = len(values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=values.__getitem__)):
        running = max(running, min(1.0, (m - rank) * values[i]))
        adjusted[i] = running
    return adjusted
