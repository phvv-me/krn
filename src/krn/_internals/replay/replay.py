"""Replay of an accumulation tree on samples, in a model's precisions, with an exact binary64 oracle for checks."""

from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from .model import Model
from .tree import Tree


def replay(tree: Tree, inputs: np.ndarray, model: Model) -> np.ndarray:
    """Evaluate the tree on each row of inputs (samples by leaves) and return one output per row, in the output dtype.

    Each addition is computed in the arithmetic dtype and its partial sum is rounded to the storage dtype; the root is
    rounded to the output dtype last.
    """
    leaves = inputs.astype(model.arithmetic)
    return _sum(tree, leaves, model).astype(model.output)


def _sum(tree: Tree, leaves: np.ndarray, model: Model) -> np.ndarray:
    if isinstance(tree, int):
        return leaves[:, tree]
    left, right = tree
    partial = _sum(left, leaves, model) + _sum(right, leaves, model)
    return partial.astype(model.storage).astype(model.arithmetic)


def replay_exact(tree: Tree, row: Sequence[float]) -> float:
    """Evaluate the tree on one finite row in binary64, rounding each addition once from its exact rational sum.

    This is an independent oracle for the vectorized replay under a binary64 model: the same tree, computed with
    Fraction and CPython's correctly rounded float conversion instead of the array operator.
    """
    if isinstance(tree, int):
        return row[tree]
    left, right = tree
    return float(Fraction(replay_exact(left, row)) + Fraction(replay_exact(right, row)))


def exact_sum(row: Sequence[float]) -> float:
    """The sum of one finite row computed exactly, then rounded once to binary64: the reference no tree rounds to."""
    return float(sum((Fraction(value) for value in row), Fraction(0)))


def exact_sums(inputs: np.ndarray) -> np.ndarray:
    """The exact sum of each row of inputs (samples by leaves), each rounded once to binary64."""
    return np.array([exact_sum(row) for row in inputs.tolist()])
