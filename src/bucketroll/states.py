"""Delinquency states and the transitions the delinquency logic allows."""

from __future__ import annotations

import numpy as np

# C current, B1 1-29 days past due, B2 30-59, B3 60-89, B4 90-119,
# CO charged off, PO paid off.
BASE_STATES = ("C", "B1", "B2", "B3", "B4", "CO", "PO")
SPLIT_STATES = ("C", "B1", "B1R", "B2", "B3", "B4", "CO", "PO")
CODE = {name: i for i, name in enumerate(BASE_STATES)}
C, B1, B2, B3, B4, CO, PO = range(7)

_ALLOWED = {
    "C": {"C", "B1", "B1R", "PO"},
    "B1": {"C", "B1", "B2"},
    "B1R": {"C", "B1R", "B2"},
    "B2": {"C", "B2", "B3"},
    "B3": {"C", "B3", "B4"},
    "B4": {"C", "B4", "CO"},
}


def state_names(split_repeat: bool = False) -> tuple[str, ...]:
    """State labels of the chain; ``B1R`` is B1 for borrowers previously 30+ days past due."""
    return SPLIT_STATES if split_repeat else BASE_STATES


def active_count(names: tuple[str, ...]) -> int:
    """Number of non-absorbing states (they come first in the ordering)."""
    return len(names) - 2


def allowed_mask(names: tuple[str, ...]) -> np.ndarray:
    """Boolean matrix of the transitions the delinquency logic permits (absorbing rows stay put)."""
    size = len(names)
    mask = np.zeros((size, size), dtype=bool)
    for i, src in enumerate(names):
        targets = _ALLOWED.get(src, {src})
        for j, dst in enumerate(names):
            mask[i, j] = dst in targets
    return mask
