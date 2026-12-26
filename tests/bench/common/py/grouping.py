"""Find groups of rows with common support."""

import numpy as np
from kbench.marker import preparation


@preparation
def groups(matrix):
    """Find the group height and repeating sequence of row lengths."""
    live = matrix != 0
    changes = np.flatnonzero(np.any(live[1:] != live[:-1], axis=1)) + 1
    height = int(np.gcd.reduce(np.diff(np.r_[0, changes, len(live)])))
    counts = np.count_nonzero(live[::height], axis=1)
    period = next(
        n for n in range(1, len(counts) + 1) if len(counts) % n == 0 and np.all(counts.reshape(-1, n) == counts[:n])
    )
    return height, tuple(map(int, counts[:period]))
