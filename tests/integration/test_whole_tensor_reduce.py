import re

import numpy as np
import pytest

import krn
from krn import Blocks, Matrix, Portable, Reproducibility, Vector, configure, kernel
from krn import types as T
from krn.compiler import capture
from krn.compiler.dtypes import F32
from krn.compiler.space import SingleBlockError
from krn.errors import CaptureError


@kernel
def reduce_floats(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.sum()
    out[1] = x.max()
    out[2] = x.min()
    out[3] = x.mean()


@kernel
def reduce_ints(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    out[0] = x.sum()
    out[1] = x.prod()
    out[2] = x.max()
    out[3] = x.min()


@kernel
def reduce_matrix(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.sum()
    out[1] = x.max()


@kernel
def float_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.sum()


@kernel
def int_sum(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    out[0] = x.sum()


@kernel
def max_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.max()


def test_float_whole_tensor_reductions_match_numpy_on_every_device() -> None:
    x = np.arange(1, 101, dtype=np.float32)
    want = np.array([x.astype(np.float64).sum(), x.max(), x.min(), x.astype(np.float64).mean()], np.float64)
    for device in krn.devices():
        with device:
            out = np.zeros(4, np.float32)
            reduce_floats(x, out, launch=Blocks(1, threads=64))
            np.testing.assert_allclose(out, want, rtol=1e-6, err_msg=str(device))


def test_long_ragged_float_sum_stays_within_eight_fp32_spacings() -> None:
    x = np.random.default_rng(20261111).uniform(size=1_000_003).astype(np.float32)
    expected = x.sum(dtype=np.float64)
    for device in krn.devices():
        with device:
            result = np.zeros(1, dtype=np.float32)
            float_sum(x, result)
            np.testing.assert_allclose(result, expected, atol=8 * np.spacing(np.float32(expected)), rtol=0)


def test_integer_whole_tensor_reductions_are_exact_on_every_device() -> None:
    values = [3, -2, 5, 1, -4, 2, 6, -1, 7]
    x = np.array(values, np.int32)
    want = [sum(values), _python_product(values), max(values), min(values)]
    for device in krn.devices():
        with device:
            out = np.zeros(4, np.int32)
            reduce_ints(x, out, launch=Blocks(1, threads=32))
            assert out.tolist() == want, str(device)


def test_matrix_reductions_fold_every_element_on_every_device() -> None:
    x = np.arange(15, dtype=np.float32).reshape(3, 5) - 6
    want = np.array([x.astype(np.float64).sum(), x.max()], np.float64)
    for device in krn.devices():
        with device:
            out = np.zeros(2, np.float32)
            reduce_matrix(x, out, launch=Blocks(1, threads=32))
            np.testing.assert_allclose(out, want, rtol=1e-6, err_msg=str(device))


def test_the_round_count_follows_the_launch_and_an_empty_sum_is_zero_on_every_device() -> None:
    """The rounds are ceil(size / threads), a count the launch fixes: 1000 elements over 32 threads take 32 rounds, and
    the index guard keeps every read inside the tensor. An empty tensor takes no round and sums to zero."""
    x = np.arange(1, 1001, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(1, np.float32)
            float_sum(x, out, launch=Blocks(1, threads=32))
            assert out[0] == np.float32(500500.0), str(device)
            out = np.ones(1, np.float32)
            float_sum(np.zeros(0, np.float32), out, launch=Blocks(1, threads=32))
            assert out[0] == 0.0, str(device)


def test_a_body_with_no_loop_runs_in_one_block_without_a_launch_argument_on_every_device() -> None:
    x = np.arange(1, 101, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(4, np.float32)
            reduce_floats(x, out)
            assert out[0] == np.float32(5050.0), str(device)


def test_a_multi_block_launch_is_refused_by_name_on_every_device() -> None:
    x = np.arange(1, 101, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(4, np.float32)
            with pytest.raises(SingleBlockError, match=r"2 blocks.*Blocks\(1, threads="):
                reduce_floats(x, out, launch=Blocks(2, threads=64))


def test_max_of_no_elements_is_refused_by_name_on_every_device() -> None:
    empty = np.zeros(0, np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(1, np.float32)
            with pytest.raises(ValueError, match="no elements"):
                max_of(empty, out, launch=Blocks(1, threads=32))


def test_a_float_sum_is_refused_under_portable_reproducibility_on_every_device() -> None:
    """The refusal names the reason that applies on this device (the target's own refusal of the canonical tree) and the
    way out. A device that admits the canonical sum is run by test_portable_reduction.py instead."""
    for device in krn.devices():
        with device:
            reason = capture.canonical_refusal(device.target, F32, "cg.plus")
            if reason is None:
                continue
            portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
            with (
                configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
                pytest.raises(CaptureError, match=re.escape(reason) + r".*Instead: request reproducibility=native"),
            ):
                float_sum(np.ones(8, np.float32), np.zeros(1, np.float32), launch=Blocks(1, threads=32))


def test_an_integer_sum_is_admitted_under_portable_reproducibility_on_every_device() -> None:
    x = np.array([4, -9, 12, 3, 7, -1, 0, 5], np.int32)
    for device in krn.devices():
        with device:
            out = np.zeros(1, np.int32)
            portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
            with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
                int_sum(x, out, launch=Blocks(1, threads=32))
            assert out[0] == int(x.sum()), str(device)


def _python_product(values: list[int]) -> int:
    """The product of `values` as a 32-bit wrapping integer, which an i32 kernel computes."""
    product = 1
    for value in values:
        product = (product * value) & 0xFFFFFFFF
    return product - (1 << 32) if product >= 1 << 31 else product
