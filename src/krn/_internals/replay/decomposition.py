"""Split an observed error at the replay: what the tree's rounding explains, and the gap the observation leaves."""

import numpy as np

from krn._internals.dataclass import value

from .model import Model
from .replay import exact_sums, replay
from .tree import Tree


@value
class Decomposition:
    """The error of each observed output against the exact sum, split at the tree's replay, one value per sample.

    total: observed minus exact.
    tree: replayed minus exact, the rounding error the tree itself makes.
    gap: observed minus replayed; zero wherever the tree reproduces the output bit for bit.
    """

    total: np.ndarray
    tree: np.ndarray
    gap: np.ndarray


def decompose(tree: Tree, inputs: np.ndarray, outputs: np.ndarray, model: Model) -> Decomposition:
    """Decompose the observed outputs of one candidate tree over the samples, in binary64.

    A nonzero gap means the observation is not this tree's replay in this model, so the tree's rounding error does not
    account for the observed error on that sample.
    """
    replayed = replay(tree, inputs, model).astype(np.float64)
    observed = outputs.astype(np.float64)
    exact = exact_sums(inputs)
    return Decomposition(total=observed - exact, tree=replayed - exact, gap=observed - replayed)
