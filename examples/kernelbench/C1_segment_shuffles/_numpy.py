"""Correctness folder C1 (segments) in NumPy: every warp of 32 lanes as an array of (warps, lanes), and each segment
operation as a gather with an index array, checked against the closed form of common.py on every thread."""

import numpy as np
from kbench import setup

LANES = 32
WIDTHS = (2, 4, 8, 16, 32)
STEPS = 32


def gather(values: np.ndarray, lanes: np.ndarray) -> np.ndarray:
    """Each lane's value from the lane index in `lanes`, row by row."""
    return np.take_along_axis(values, lanes, axis=1)


@setup
def check(data):
    (codes,) = data.inputs
    values = codes.astype(np.int64).reshape(-1, LANES)
    lane = np.arange(LANES)
    blocks = []
    for width in WIDTHS:
        base = lane // width * width
        columns = [gather(values, np.broadcast_to(base + (values & (LANES - 1)) % width, values.shape))]
        steps = np.arange(STEPS)[:, None]
        for sources in (lane ^ steps, lane - steps, lane + steps):
            for source in sources:
                valid = (source >= base) & (source < base + width)
                columns.append(gather(values, np.broadcast_to(np.where(valid, source, lane), values.shape)))
        blocks.append(np.stack(columns, axis=2))
    data.check(np.concatenate(blocks, axis=2).reshape(codes.size, -1).astype(np.float64))
