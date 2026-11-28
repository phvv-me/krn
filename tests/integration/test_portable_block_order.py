"""The canonical block order under reproducibility=portable on every device `krn.devices()` lists.

A block's sum and its inclusive scan fold the threads of the block in one fixed tree: each group of 32 consecutive
threads runs the halving butterfly (16, 8, 4, 2, 1) or the Hillis-Steele steps of a warp, and the group totals
compose in group order. Where `capture.canonical_refusal` admits the float add, the bits equal a float32 NumPy run of
that tree, for the sum and for the product scan that shares it; elsewhere the refusal is named. A block that ends in a
partial group is a scan's case, which the scan folds, and a sum's case, which the launch refuses by name."""

import numpy as np
import pytest

import krn
from krn import Blocks, Portable, Reproducibility, Vector, block, cg, configure, grid, kernel
from krn import types as T
from krn.compiler import capture
from krn.compiler.dtypes import F32
from krn.errors import CaptureError, TargetError
from krn.runtime.host import Device
from krn.runtime.settings import Configuration


@kernel
def block_sum_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = block.sum(x[i])


@kernel
def block_scan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.plus)


@kernel
def block_product_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.times)


def portable(device: Device) -> Configuration:
    return configure(
        reproducibility=Reproducibility.PORTABLE, portable=Portable(targets=(device.target.arch,), dtypes=(T.f32,))
    )


def halving_tree(x: np.ndarray) -> np.float32:
    """The canonical block sum: each group of 32 lanes halves by 16, 8, 4, 2, 1, then the group totals fold in group
    order, in float32."""
    totals = []
    for group in x.reshape(-1, 32):
        lanes = group.copy()
        for offset in (16, 8, 4, 2, 1):
            lanes = (lanes + lanes[np.arange(32) ^ offset]).astype(np.float32)
        totals.append(lanes[0])
    total = totals[0]
    for group_total in totals[1:]:
        total = np.float32(total + group_total)
    return np.float32(total)


def hillis_steele_tree(x: np.ndarray, combine: np.ufunc) -> np.ndarray:
    """The canonical block scan: each group of 32 lanes scans by the steps 1, 2, 4, 8, 16, lane `l` combining lane
    `l - d` into itself when it has one; each group then combines the totals of the groups before it, in group order."""
    groups = []
    for start in range(0, x.size, 32):
        lanes = x[start : start + 32].astype(np.float32).copy()
        distance = 1
        while distance < lanes.size:
            step = lanes.copy()
            for lane in range(distance, lanes.size):
                step[lane] = combine(lanes[lane - distance], lanes[lane])
            lanes = step
            distance *= 2
        groups.append(lanes)
    out = np.empty(x.size, np.float32)
    for group, lanes in enumerate(groups):
        start = 32 * group
        if group == 0:
            out[start : start + lanes.size] = lanes
            continue
        carry = groups[0][-1]
        for earlier in range(1, group):
            carry = combine(carry, groups[earlier][-1])
        out[start : start + lanes.size] = combine(carry, lanes)
    return out


@pytest.mark.parametrize("threads", [64, 128, 256])
def test_block_sum_matches_the_canonical_tree_where_the_canonical_sum_is_admitted(threads: int) -> None:
    rng = np.random.default_rng(461)
    for device in krn.devices():
        x = (rng.standard_normal(threads) * 10).astype(np.float32)
        out = np.zeros(threads, np.float32)
        if capture.canonical_refusal(device.target, F32, "cg.plus") is not None:
            with portable(device), pytest.raises((CaptureError, TargetError), match=device.target.arch):
                block_sum_each[device](x, out, launch=Blocks(1, threads=threads))
            continue
        with portable(device):
            block_sum_each[device](x, out, launch=Blocks(1, threads=threads))
        want = np.full(threads, halving_tree(x), np.float32)
        np.testing.assert_array_equal(out.view(np.uint32), want.view(np.uint32), err_msg=str(device))


@pytest.mark.parametrize(
    ("scan", "combine"), [(block_scan_each, np.add), (block_product_each, np.multiply)], ids=["sum", "product"]
)
@pytest.mark.parametrize("threads", [48, 64, 128, 256])
def test_block_scan_matches_the_canonical_tree_where_the_canonical_sum_is_admitted(
    scan: krn.Kernel, combine: np.ufunc, threads: int
) -> None:
    rng = np.random.default_rng(462)
    for device in krn.devices():
        if combine is np.multiply:
            x = rng.uniform(0.9, 1.1, threads).astype(np.float32)  # a product of 256 such values stays in range
        else:
            x = (rng.standard_normal(threads) * 10).astype(np.float32)
        out = np.zeros(threads, np.float32)
        operator = "cg.times" if combine is np.multiply else "cg.plus"
        if capture.canonical_refusal(device.target, F32, operator) is not None:
            with portable(device), pytest.raises((CaptureError, TargetError), match=device.target.arch):
                scan[device](x, out, launch=Blocks(1, threads=threads))
            continue
        with portable(device):
            scan[device](x, out, launch=Blocks(1, threads=threads))
        want = hillis_steele_tree(x, combine)
        np.testing.assert_array_equal(out.view(np.uint32), want.view(np.uint32), err_msg=str(device))


def test_a_block_sum_of_a_partial_warp_is_refused_by_name_at_launch() -> None:
    for device in krn.devices():
        if capture.canonical_refusal(device.target, F32, "cg.plus") is not None:
            continue
        x = np.ones(48, np.float32)
        out = np.zeros(48, np.float32)
        with portable(device), pytest.raises(TargetError, match="partial warp"):
            block_sum_each[device](x, out, launch=Blocks(1, threads=48))


@kernel
def max_scan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.greater)


@kernel
def keep_sum(a, b):
    return a + b


@kernel
def user_scan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], keep_sum)


def maximum_oracle(values: np.ndarray) -> np.float32:
    """The largest of `values`, with +0 ranked above -0, and NaN when any value is NaN, as krn's maximum orders them."""
    if np.isnan(values).any():
        return np.float32(np.nan)
    return max(values, key=lambda v: (float(v), 0 if np.signbit(v) else 1))


def test_a_maximum_block_scan_is_admitted_where_its_row_holds_and_gives_one_answer_in_any_order() -> None:
    rng = np.random.default_rng(463)
    values = np.concatenate([rng.standard_normal(58) * 10, [0.0, -0.0, -0.0, 0.0, 3.0, -3.0]]).astype(np.float32)
    with_nan = values.copy()
    with_nan[17] = np.float32(np.nan)
    for device in krn.devices():
        if capture.canonical_refusal(device.target, F32, "cg.greater") is not None:
            with portable(device), pytest.raises((CaptureError, TargetError), match=device.target.arch):
                max_scan_each[device](values, np.zeros(64, np.float32), launch=Blocks(1, threads=64))
            continue
        for data in (values, with_nan):
            lasts = set()
            for _ in range(8):
                x = rng.permutation(data).astype(np.float32)
                out = np.zeros(64, np.float32)
                with portable(device):
                    max_scan_each[device](x, out, launch=Blocks(1, threads=64))
                lasts.add(int(out.view(np.uint32)[-1]))
            assert lasts == {int(np.float32(maximum_oracle(data)).view(np.uint32))}, str(device)


def test_a_user_operator_block_scan_is_refused_by_name_under_portable_on_every_device() -> None:
    for device in krn.devices():
        with portable(device), pytest.raises((CaptureError, TargetError), match="keep_sum"):
            user_scan_each[device](np.ones(64, np.float32), np.zeros(64, np.float32), launch=Blocks(1, threads=64))
