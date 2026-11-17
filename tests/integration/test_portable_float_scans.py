"""Floating scans under reproducibility=portable on every device `krn.devices()` lists.

A 16-bit and a bfloat16 block scan are refused by name on every device, and so is a float32 affine pair scan, whose
partial results compose in launch order and so have no canonical tree. A tile scan of floats (a tile of one warp) folds
in the Hillis-Steele order of its lanes, admitted where the canonical sum is (the same admission function,
`capture.canonical_refusal`); there the bits equal a NumPy run of that order, and elsewhere the refusal is named. A
float32 block scan is admitted by that function as well, and its bits are checked in test_portable_block_order.py. Each
case names the portable spec of its own dtype, so the refusal is the scan's, not a missing setting."""

import numpy as np
import pytest

import krn
from krn import Blocks, Portable, Reproducibility, Vector, cg, configure, grid, kernel, warp
from krn import types as T
from krn.compiler import capture
from krn.compiler.dtypes import F32
from krn.errors import CaptureError, TargetError
from krn.types.numbers.floating import FloatingPoint


@kernel
def compose(a1, b1, a2, b2):
    return a2 * a1, a2 * b1 + b2


@kernel
def sum_block_f16(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.plus)


@kernel
def sum_block_bf16(x: Vector[T.bf16], out: Vector[T.bf16]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.plus)


@kernel
def affine_pairs_f32(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    total_a, total_b = group.inclusive_scan_pair(a[i], b[i], compose)
    out[i] = total_a + total_b


THREADS = 32
CASES = [
    ("a 16-bit float inclusive sum", sum_block_f16, T.f16),
    ("a bfloat16 inclusive sum", sum_block_bf16, T.bf16),
    ("a float32 affine pair scan", affine_pairs_f32, T.f32),
]


@pytest.mark.parametrize(("name", "scan", "dtype"), CASES, ids=[case[0] for case in CASES])
def test_a_float_scan_is_refused_under_portable_reproducibility_on_every_device(
    name: str, scan: krn.Kernel, dtype: type[FloatingPoint]
) -> None:
    for device in krn.devices():
        portable = Portable(targets=(device.target.arch,), dtypes=(dtype,))
        arrays = [krn.empty(THREADS, dtype=dtype, device=device) for _ in range(3 if scan is affine_pairs_f32 else 2)]
        with (
            configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
            pytest.raises((CaptureError, TargetError), match="reproducibility=portable"),
        ):
            scan[device](*arrays, launch=Blocks(1, threads=THREADS))


@kernel
def tile_sum_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size())
    i = grid.thread_rank()
    out[i] = tile.inclusive_scan(x[i], cg.plus)


def tile_hillis_steele(x: np.ndarray, width: int) -> np.ndarray:
    """The inclusive sum of each tile of `width` lanes in the order the tile scan folds: lane i adds lane i - d for
    d = 1, 2, 4, ..., each step reading the previous step's values, in float32."""
    out = x.copy()
    for start in range(0, x.size, width):
        lanes = out[start : start + width].copy()
        distance = 1
        while distance < width:
            step = lanes.copy()
            for lane in range(distance, width):
                step[lane] = np.float32(lanes[lane - distance] + lanes[lane])
            lanes = step
            distance *= 2
        out[start : start + width] = lanes
    return out


def test_a_tile_float_scan_is_admitted_where_the_canonical_sum_is_and_refused_by_name_elsewhere() -> None:
    x = (np.random.default_rng(461).standard_normal(64) * 10).astype(np.float32)
    for device in krn.devices():
        width = device.target.warp_size  # the tile is one warp, a capture-time constant of the target
        portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
        if capture.canonical_refusal(device.target, F32, "cg.plus") is not None:
            with (
                configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
                pytest.raises((CaptureError, TargetError), match=device.target.arch),
            ):
                tile_sum_f32[device](x, np.zeros_like(x), launch=Blocks(1, threads=64))
            continue
        out = np.zeros_like(x)
        with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
            tile_sum_f32[device](x, out, launch=Blocks(1, threads=64))
        want = tile_hillis_steele(x, width)
        np.testing.assert_array_equal(out.view(np.uint32), want.view(np.uint32), err_msg=str(device))
