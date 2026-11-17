"""The exact route: binary64 RNE over positive integers, where every addition and every error is an exact integer.

Inside its model each addition is the correctly rounded binary64 sum, computed with integers, so a replayed output and
its error against the exact sum are exact integers, and the moments over the samples are exact rationals. The route
admits a binary64 model over positive integer-valued samples whose exact row sums stay finite. Any other model or
sample is refused by name; the empirical moments remain the path for it.
"""

from fractions import Fraction

import numpy as np

from krn._internals.dataclass import value

from .model import Model
from .tree import Tree

BINARY64 = np.dtype(np.float64)
_SIGNIFICAND_BITS = 53
_MAXIMUM_FINITE = ((1 << _SIGNIFICAND_BITS) - 1) << (1023 - (_SIGNIFICAND_BITS - 1))


@value
class ExactMoments:
    """The moments of each candidate's exact error over the samples, as rationals.

    mean: per candidate, the mean error.
    mse: per candidate, the mean of the squared error.
    covariance: candidates by candidates, the covariance of the error vectors with the sample count as divisor.
    """

    mean: tuple[Fraction, ...]
    mse: tuple[Fraction, ...]
    covariance: tuple[tuple[Fraction, ...], ...]


def exact_moments(trees: tuple[Tree, ...], inputs: np.ndarray, model: Model) -> ExactMoments:
    """The exact moments of each tree's error against the exact sum, over the same samples.

    inputs: samples by leaves, each a positive integer-valued number in the model's input dtype.
    Raises ValueError or TypeError naming the condition when the model or a sample lies outside the route.
    """
    rows = _admitted_rows(inputs, model)
    errors = [[integer_replay(tree, row) - sum(row) for tree in trees] for row in rows]
    return _moments(errors)


def integer_replay(tree: Tree, row: tuple[int, ...]) -> int:
    """The binary64 replay of the tree on one positive-integer row, every addition rounded to binary64 exactly."""
    if isinstance(tree, int):
        return row[tree]
    left, right = tree
    return round_binary64(integer_replay(left, row) + integer_replay(right, row))


def round_binary64(value: int) -> int:
    """The positive integer rounded to binary64 with ties to even, computed exactly from its binade's spacing."""
    quantum = 1 << max(0, value.bit_length() - _SIGNIFICAND_BITS)
    quotient, remainder = divmod(value, quantum)
    if 2 * remainder > quantum or (2 * remainder == quantum and quotient % 2):
        quotient += 1
    return quotient * quantum


def _admitted_rows(inputs: np.ndarray, model: Model) -> list[tuple[int, ...]]:
    if {model.input, model.arithmetic, model.storage, model.output} != {BINARY64}:
        raise ValueError("the exact route admits binary64 in every step; the empirical moments take other models")
    if inputs.dtype != BINARY64:
        raise TypeError(f"the exact route takes binary64 samples, not {inputs.dtype}")
    if inputs.ndim != 2 or inputs.shape[0] < 1:
        raise ValueError("the exact route needs at least one sample of one or more leaves")
    rows = [tuple(_integer(sample) for sample in row) for row in inputs.tolist()]
    if any(sum(row) > _MAXIMUM_FINITE for row in rows):
        raise ValueError("a sample's exact sum overflows binary64, so the exact route does not admit it")
    return rows


def _integer(sample: float) -> int:
    if not (sample > 0 and sample.is_integer()):
        raise ValueError(f"the exact route admits positive integer samples, not {sample!r}")
    return int(sample)


def _moments(errors: list[list[int]]) -> ExactMoments:
    samples = len(errors)
    columns = list(zip(*errors, strict=True))
    mean = [Fraction(sum(column), samples) for column in columns]
    cross = [[Fraction(sum(a * b for a, b in zip(x, y, strict=True)), samples) for y in columns] for x in columns]
    return ExactMoments(
        mean=tuple(mean),
        mse=tuple(cross[k][k] for k in range(len(columns))),
        covariance=tuple(
            tuple(cross[i][j] - mean[i] * mean[j] for j in range(len(columns))) for i in range(len(columns))
        ),
    )
