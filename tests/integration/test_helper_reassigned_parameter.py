"""A `@kernel` helper that reassigns one of its parameters keeps the reassigned value across its loop, on every device
`krn.devices()` lists, whether the caller passes a literal for it or a value computed on the device, and whether the
parameter is annotated or not. A literal the body reassigns outside any loop still folds as a capture-time constant, so
`bounded` takes it as a bound. Two steps of the loop give the carry a second pass to lose, and NumPy is the oracle.
"""

import numpy as np

import krn
from krn import Blocks, Const, Items, Matrix, Vector, bounded, cg, grid, kernel
from krn import types as T

LANES = 1024
ROWS = 64
LENGTH = 8192  # two steps of LANES * 4 values per row


@kernel
def scan_span(
    x: Matrix[T.f32],
    y: Matrix[T.f32],
    r: T.u32,
    lane: T.u32,
    start: T.u32,
    stop: T.u32,
    carry: T.f32,
    lanes: Const[int],
) -> T.f32:
    group = cg.this_thread_block()
    for s in range(start, stop, lanes * 4):
        i = s + lane * 4
        v0 = x[r, i] if i < x.shape[1] else T.f32(0)
        v1 = x[r, i + 1] if i + 1 < x.shape[1] else T.f32(0)
        v2 = x[r, i + 2] if i + 2 < x.shape[1] else T.f32(0)
        v3 = x[r, i + 3] if i + 3 < x.shape[1] else T.f32(0)
        s1 = v0 + v1
        s2 = s1 + v2
        s3 = s2 + v3
        before = carry + group.inclusive_scan(s3, cg.plus) - s3
        if i < x.shape[1]:
            y[r, i] = before + v0
        if i + 1 < x.shape[1]:
            y[r, i + 1] = before + s1
        if i + 2 < x.shape[1]:
            y[r, i + 2] = before + s2
        if i + 3 < x.shape[1]:
            y[r, i + 3] = before + s3
        carry += group.reduce(s3, cg.plus)
    return carry


@kernel
def scan_unannotated(
    x: Matrix[T.f32], y: Matrix[T.f32], r: T.u32, lane: T.u32, start: T.u32, stop: T.u32, carry, lanes: Const[int]
):
    group = cg.this_thread_block()
    for s in range(start, stop, lanes * 4):
        i = s + lane * 4
        v0 = x[r, i] if i < x.shape[1] else T.f32(0)
        v1 = x[r, i + 1] if i + 1 < x.shape[1] else T.f32(0)
        v2 = x[r, i + 2] if i + 2 < x.shape[1] else T.f32(0)
        v3 = x[r, i + 3] if i + 3 < x.shape[1] else T.f32(0)
        s1 = v0 + v1
        s2 = s1 + v2
        s3 = s2 + v3
        before = carry + group.inclusive_scan(s3, cg.plus) - s3
        if i < x.shape[1]:
            y[r, i] = before + v0
        if i + 1 < x.shape[1]:
            y[r, i + 1] = before + s1
        if i + 2 < x.shape[1]:
            y[r, i + 2] = before + s2
        if i + 3 < x.shape[1]:
            y[r, i + 3] = before + s3
        carry += group.reduce(s3, cg.plus)
    return carry


@kernel
def literal_carry(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    row, lane = grid.block_rank(), cg.this_thread_block().thread_rank()
    scan_span(x, y, row, lane, T.u32(0), T.u32(x.shape[1]), T.f32(0), LANES)


@kernel
def computed_carry(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    group = cg.this_thread_block()
    row, lane = grid.block_rank(), group.thread_rank()
    zero = group.reduce(T.f32(0), cg.plus)
    scan_span(x, y, row, lane, T.u32(0), T.u32(x.shape[1]), zero, LANES)


@kernel
def unannotated_carry(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    row, lane = grid.block_rank(), cg.this_thread_block().thread_rank()
    scan_unannotated(x, y, row, lane, T.u32(0), T.u32(x.shape[1]), T.f32(0), LANES)


@kernel
def capacity_reassigned_once(x: Matrix[T.f32], out: Vector[T.f32], width) -> None:
    width = width
    out[0:1] = x[0, bounded(0, x.shape[1], width)].sum(keepdims=True)


@kernel
def call_capacity(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    capacity_reassigned_once(x, out, 8)


def test_a_reassigned_helper_parameter_keeps_its_value_across_steps_on_every_device() -> None:
    x = np.random.default_rng(11).uniform(0.0, 1.0, (ROWS, LENGTH)).astype(np.float32)
    want = np.cumsum(x.astype(np.float64), axis=1)
    for device in krn.devices():
        for label, launch in (
            ("literal carry", literal_carry),
            ("computed carry", computed_carry),
            ("unannotated carry", unannotated_carry),
        ):
            y = krn.empty((ROWS, LENGTH), dtype=T.f32, device=device)
            launch[device](krn.tensor(x, device=device), y, launch=Blocks(ROWS, threads=LANES))
            np.testing.assert_allclose(y.numpy(), want, rtol=1e-5, err_msg=f"{device.target.arch}: {label}")


def test_a_literal_reassigned_once_outside_a_loop_still_folds_as_a_capacity_on_every_device() -> None:
    x = np.ones((4, 16), np.float32)
    for device in krn.devices():
        out = krn.zeros((1,), dtype=T.f32, device=device)
        call_capacity[device](krn.tensor(x, device=device), out, launch=Items(1))
        np.testing.assert_array_equal(out.numpy(), [8.0], err_msg=device.target.arch)
