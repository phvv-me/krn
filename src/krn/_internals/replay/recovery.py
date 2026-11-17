"""Recover the accumulation tree that reproduces observed outputs bit for bit, or say why they do not fix one."""

import numpy as np

from krn._internals.dataclass import value

from .model import Model
from .replay import replay
from .status import RecoveryStatus
from .tree import Tree, unordered_trees

MAX_LEAVES = 7  # (2n-3)!! trees: 945 at six leaves, 10395 at seven; a larger scope is refused, never sampled


@value
class Recovery:
    """What the observations determine about the tree.

    status: how the recovery ended, see RecoveryStatus.
    trees: the trees that reproduce every output, empty unless the status is UNIQUE or AMBIGUOUS.
    candidates: the trees compared.
    additions: the scalar additions the comparison performed, candidates times (leaves - 1) times samples.
    """

    status: RecoveryStatus
    trees: tuple[Tree, ...]
    candidates: int
    additions: int


def recover(inputs: np.ndarray, outputs: np.ndarray, model: Model) -> Recovery:
    """Find the trees over the input columns whose replay matches every observed output bit for bit.

    inputs: observed samples by leaves, in the model's input dtype.
    outputs: one observed output per sample, in the model's output dtype.
    """
    if inputs.dtype != model.input or outputs.dtype != model.output:
        raise TypeError(
            f"inputs must be {model.input} and outputs {model.output}, not {inputs.dtype} and {outputs.dtype}"
        )
    samples, leaves = inputs.shape
    if leaves < 1 or samples < 1 or outputs.shape != (samples,):
        raise ValueError("a recovery needs at least one leaf, one sample, and one output per sample")
    if leaves > MAX_LEAVES:
        return Recovery(status=RecoveryStatus.OUT_OF_SCOPE, trees=(), candidates=0, additions=0)
    candidates = unordered_trees(range(leaves))
    observed = outputs.tobytes()
    trees = tuple(tree for tree in candidates if replay(tree, inputs, model).tobytes() == observed)
    return Recovery(
        status=_status(len(trees)),
        trees=trees,
        candidates=len(candidates),
        additions=len(candidates) * (leaves - 1) * samples,
    )


def _status(matches: int) -> RecoveryStatus:
    if matches == 0:
        return RecoveryStatus.NO_MATCH
    return RecoveryStatus.UNIQUE if matches == 1 else RecoveryStatus.AMBIGUOUS
