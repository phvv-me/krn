"""KernelBench level 1, the normalizations: (x - center) / (reduce(|x - center| ** p) + eps) ** (1 / p) over the
problem's axes, in float64."""

import numpy as np


def reference(
    x: np.ndarray,
    kind: str = "",
    axes: list[int] | None = None,
    groups: int = 0,
    center: bool = False,
    p: int = 2,
    mean: bool = True,
    eps: float = 0.0,
) -> np.ndarray:
    """`x` normalized in float64: with `groups`, each group of channels and the later axes is one line."""
    wide = x.astype(np.float64)
    lines = wide.reshape(x.shape[0], groups, -1) if groups else wide
    over = (2,) if groups else tuple(axes or ())
    moved = lines - lines.mean(axis=over, keepdims=True) if center else lines
    powered = np.abs(moved) if p == 1 else moved * moved
    reduced = powered.mean(axis=over, keepdims=True) if mean else powered.sum(axis=over, keepdims=True)
    spread = reduced + eps if p == 1 else np.sqrt(reduced + eps)
    return (moved / spread).reshape(x.shape)
