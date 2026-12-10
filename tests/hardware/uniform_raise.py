"""Bug row 1355: a read at a block-uniform index (`targets[offset + row]`) before a block's reduce was refused as a
raise that could strand the barrier. Four forms on every device, each printing its refusal or its error against
NumPy: the scalar read, the read as another read's index, an `items` loop over rows, and a row tile's sum. Run from a
tree's root with `PYTHONPATH=src:.`."""

import logging

import numpy as np

import krn
from krn import Blocks, Matrix, T, Vector, block, cg, items, kernel
from krn.errors import CaptureError

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
log = logging.getLogger("uniform")
ROWS, COLUMNS, OFFSET = 4, 3000, 2


@kernel
def scalar(x: Matrix[T.f32], targets: Vector[T.i32], out: Vector[T.f32], offset: T.i64, lanes: int) -> None:
    group = cg.this_thread_block()
    row, lane = block.index().x, block.thread_rank()
    label = targets[offset + row]
    total = 0.0
    for column in range(lane, x.shape[1], lanes):
        total += x[row, column]
    total = group.reduce(total, cg.plus)
    if lane == 0:
        out[row] = total + x[row, label]


@kernel
def nested(x: Matrix[T.f32], targets: Vector[T.i32], out: Vector[T.f32], offset: T.i64, lanes: int) -> None:
    group = cg.this_thread_block()
    row, lane = block.index().x, block.thread_rank()
    picked = x[row, targets[offset + row]]
    total = 0.0
    for column in range(lane, x.shape[1], lanes):
        total += x[row, column]
    total = group.reduce(total, cg.plus)
    if lane == 0:
        out[row] = total + picked


@kernel
def tiled(x: Matrix[T.f32], targets: Vector[T.i32], out: Vector[T.f32], offset: T.i64, lanes: int) -> None:
    row, lane = block.index().x, block.thread_rank()
    label = targets[offset + row]
    total = x[row, :].sum()
    if lane == 0:
        out[row] = total + x[row, label]


@kernel
def lines(x: Matrix[T.f32], targets: Vector[T.i32], out: Vector[T.f32], offset: T.i64) -> None:
    for row in items(x.shape[0]):
        label = targets[offset + row]
        out[row] = x[row, :].sum() + x[row, label]


def main() -> None:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((ROWS, COLUMNS)).astype(np.float32)
    labels = rng.integers(0, COLUMNS, ROWS + OFFSET).astype(np.int32)
    want = data.astype(np.float64).sum(axis=1) + data[np.arange(ROWS), labels[OFFSET:]]
    for device in krn.devices():
        lanes = device.target.block_lanes(128)
        x, targets = krn.tensor(data, device=device), krn.tensor(labels, device=device)
        for name, form in {"scalar": scalar, "nested": nested, "tiled": tiled, "lines": lines}.items():
            out = krn.zeros(ROWS, dtype=T.f32, device=device)
            try:
                if form is lines:
                    form(x, targets, out, OFFSET)
                else:
                    form(x, targets, out, OFFSET, lanes, launch=Blocks(ROWS, threads=lanes))
                error = float(np.abs(out.numpy() - want).max())
            except CaptureError as refused:
                log.info("%s %s: %s: %s", device.target.arch, name, type(refused).__name__, refused)
                continue
            log.info("%s %s: max error %.2e", device.target.arch, name, error)


if __name__ == "__main__":
    main()
