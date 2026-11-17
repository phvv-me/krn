"""Empirical error moments of candidate trees over shared samples, and the model forecast kept apart from them.

The errors are replays measured against the exact sum, so every tree sees the same samples and the same reference.
`forecast_bound` is a model forecast, not an observation, and is never mixed into the moments.
"""

import numpy as np

from krn._internals.dataclass import value

from .model import Model
from .replay import exact_sums, replay
from .tree import Tree


@value
class Moments:
    """The error of each candidate over the same samples.

    mean: per candidate, the mean error against the exact sum.
    mse: per candidate, the mean of the squared error.
    covariance: candidates by candidates, the covariance of the error vectors with the sample count as divisor.
    """

    mean: tuple[float, ...]
    mse: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]


def replay_errors(trees: tuple[Tree, ...], inputs: np.ndarray, model: Model) -> np.ndarray:
    """Replay error per sample (rows) and candidate (columns): the replayed output minus the exact sum, in binary64."""
    exact = exact_sums(inputs)
    return np.column_stack([replay(tree, inputs, model).astype(np.float64) - exact for tree in trees])


def moments(errors: np.ndarray) -> Moments:
    """Moments of error vectors shaped (samples, candidates)."""
    mean = errors.mean(axis=0)
    centered = errors - mean
    covariance = centered.T @ centered / len(errors)
    return Moments(
        mean=tuple(mean.tolist()),
        mse=tuple((errors**2).mean(axis=0).tolist()),
        covariance=tuple(tuple(row) for row in covariance.tolist()),
    )


def forecast_bound(inputs: np.ndarray, model: Model) -> np.ndarray:
    """Per sample, the textbook forecast gamma_n times the sum of absolute values, with n the leaf count.

    gamma_n = n u / (1 - n u) and u is the unit roundoff of the storage dtype. It bounds a replay whose arithmetic,
    storage and output share one binary dtype, and it is a forecast: no observed output enters it.
    """
    leaves = inputs.shape[1]
    unit = float(np.finfo(model.storage).eps) / 2
    gamma = leaves * unit / (1 - leaves * unit)
    return gamma * np.abs(inputs.astype(np.float64)).sum(axis=1)
