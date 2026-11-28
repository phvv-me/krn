"""KernelBench level 1, the normalizations in NumPy, in float32: the folder's formula on the host."""

from functools import partial

import numpy as np
from kbench import setup


def normalize(
    x: np.ndarray,
    kind: str = "",
    axes: list[int] | None = None,
    groups: int = 0,
    center: bool = False,
    p: int = 2,
    mean: bool = True,
    eps: float = 0.0,
) -> np.ndarray:
    lines = x.reshape(x.shape[0], groups, -1) if groups else x
    over = (2,) if groups else tuple(axes or ())
    moved = lines - lines.mean(axis=over, keepdims=True) if center else lines
    powered = np.abs(moved) if p == 1 else moved * moved
    reduced = powered.mean(axis=over, keepdims=True) if mean else powered.sum(axis=over, keepdims=True)
    spread = reduced + np.float32(eps) if p == 1 else np.sqrt(reduced + np.float32(eps))
    return (moved / spread).reshape(x.shape)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(partial(normalize, **data.params))(x))
