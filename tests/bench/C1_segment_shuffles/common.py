"""Correctness folder C1 (segments): the warp shuffles inside every sub-warp segment, in Python integers.

A warp of 32 lanes is cut into segments of `width` lanes (2, 4, 8, 16 or 32). A thread reads the value of one lane of
its own segment under four operations: a source read from its own data (`src`, the source is `value & 31` modulo the
width), a butterfly with a lane mask (`xor`), and shifts up and down by a delta. A source outside the segment returns
the thread's own value, as the `warp` frontend states. The reference has one row per thread and one column per
operation, in the order of `columns()`: for each width, the source read, then the 32 xor masks, the 32 up deltas and
the 32 down deltas. Each output is the input value of the lane it reads, so a misrouted lane changes the value it
returns.
"""

import numpy as np

WIDTHS = (2, 4, 8, 16, 32)
LANES = 32
STEPS = 32
COLUMNS_PER_WIDTH = 1 + 3 * STEPS


def columns() -> int:
    """The number of output columns: COLUMNS_PER_WIDTH for each width."""
    return len(WIDTHS) * COLUMNS_PER_WIDTH


def source_lane(lane: int, width: int, operation: str, step: int, value: int) -> int:
    """The lane whose value `lane` receives under one shuffle, with `value` the calling lane's own input."""
    base = lane // width * width
    if operation == "src":
        return base + (value & (LANES - 1)) % width
    other = {"xor": lane ^ step, "up": lane - step, "down": lane + step}[operation]
    return other if base <= other < base + width else lane


def reference(codes: np.ndarray) -> np.ndarray:
    """The value each thread receives under every column: shape (threads, columns), float64."""
    values = [int(code) for code in codes]
    rows = []
    for thread, value in enumerate(values):
        lane = thread % LANES
        warp_base = thread - lane
        row = []
        for width in WIDTHS:
            row.append(values[warp_base + source_lane(lane, width, "src", 0, value)])
            for operation in ("xor", "up", "down"):
                for step in range(STEPS):
                    row.append(values[warp_base + source_lane(lane, width, operation, step, value)])
        rows.append(row)
    return np.array(rows, np.float64)
