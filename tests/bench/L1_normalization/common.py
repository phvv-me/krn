"""KernelBench level 1, the normalizations: (x - center) / (reduce(|x - center| ** p) + eps) ** (1 / p) over the
problem's axes, in float64."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def _powered(moved: np.ndarray, p: int) -> np.ndarray:
    return np.abs(moved) if p == 1 else moved * moved


def _spread(reduced: np.ndarray | float, p: int, eps: float) -> np.ndarray | float:
    return reduced + eps if p == 1 else np.sqrt(reduced + eps)


def reference(
    x: np.ndarray,
    *,
    kind: str = "",
    axes: list[int] | None = None,
    groups: int = 0,
    center: bool = False,
    p: int = 2,
    mean: bool = True,
    eps: float = 0.0,
    rows: slice | np.ndarray = slice(None),
) -> np.ndarray:
    """`x` normalized as a float64 array of its shape.

    With `groups`, each group of channels and the later axes is one line. It reads one index of the first axis the
    lines keep at a time, or of the first axis in two passes when they keep none, so only the output is whole: batch
    normalization at kb held about 37 GB when every temporary was.
    """
    lines = x.reshape(x.shape[0], groups, -1) if groups else x
    over = (2,) if groups else tuple(axes or ())
    kept = next((axis for axis in range(lines.ndim) if axis not in over), None)
    selected = range(len(lines))[rows] if isinstance(rows, slice) else rows
    out = np.empty((len(selected), *lines.shape[1:]), np.float64)
    shape = (len(selected), *x.shape[1:])
    if kept is None:
        shift = sum(row.sum(dtype=np.float64) for row in lines) / lines.size if center else 0.0
        total = sum(_powered(row.astype(np.float64) - shift, p).sum() for row in lines)
        spread = _spread(total / lines.size if mean else total, p, eps)
        for position, index in enumerate(selected):
            out[position] = (lines[index].astype(np.float64) - shift) / spread
        return out.reshape(shape)
    if kept == 0:
        lines = lines[rows]
        rows = slice(None)
    for index in range(lines.shape[kept]):
        part = (slice(None),) * kept + (slice(index, index + 1),)
        wide = lines[part].astype(np.float64)
        moved = wide - wide.mean(axis=over, keepdims=True) if center else wide
        powered = _powered(moved, p)
        reduced = powered.mean(axis=over, keepdims=True) if mean else powered.sum(axis=over, keepdims=True)
        out[part] = moved[rows] / _spread(reduced, p, eps)
    return out.reshape(shape)
