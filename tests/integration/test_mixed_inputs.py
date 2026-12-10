import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Matrix, items, kernel, lib
from krn import types as T
from krn.errors import CaptureError
from krn.facts.targets import Apple
from krn.lib.candidates import NoCandidate


@kernel
def add_same(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(a):
        out[i, j] = a[i, j] + b[i, j]


@kernel
def add_mixed(a: Matrix[T.f16], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(a):
        out[i, j] = a[i, j] + b[i, j]


@kernel
def add_unnested(a: Matrix[T.f16], b: Matrix[T.bf16], out: Matrix[T.f32]) -> None:
    for i, j in items(a):
        out[i, j] = (a[i, j] + b[i, j]).to(T.f32)


def test_a_transposed_and_a_strided_view_add_exactly_on_every_device() -> None:
    rng = np.random.default_rng(3)
    other = rng.integers(-4, 5, size=(5, 7)).astype(np.float32)
    wide = rng.integers(-4, 5, size=(7, 10)).astype(np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros((5, 7), np.float32)
            add_same(other, wide.T[:5, :7], out)
            np.testing.assert_array_equal(out, other + wide.T[:5, :7], err_msg=f"transposed view on {device}")
            strided = wide[:, ::2][:5]
            assert not strided.flags.c_contiguous
            out = np.zeros((5, 5), np.float32)
            add_same(other[:, :5].copy(), strided, out)
            np.testing.assert_array_equal(out, other[:, :5] + strided, err_msg=f"strided view on {device}")


def test_a_float_that_holds_the_other_takes_the_sum_and_an_unnested_mix_is_refused_on_every_device() -> None:
    """CONTRIBUTING rule 53: f16 + f32 adds in f32, which holds every f16; f16 and bf16 hold neither the other, so
    their sum is refused by name."""
    a16 = np.array([[1.5, -2.25, 65504.0]], np.float16)
    b32 = np.array([[1e-8, 3.0, 1.0]], np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros((1, 3), np.float32)
            add_mixed(a16, b32, out)
            np.testing.assert_array_equal(out, a16.astype(np.float32) + b32, err_msg=str(device))
            with pytest.raises(CaptureError, match=r"dtype mismatch in `\+`: f16 and bf16"):
                add_unnested(a16, a16.astype(ml_dtypes.bfloat16), np.zeros((1, 3), np.float32))


def test_a_matmul_of_f16_by_f32_is_refused_by_name_and_names_the_dtypes_on_every_device() -> None:
    a = np.ones((4, 5), np.float16)
    b = np.ones((5, 3), np.float32)
    for device in krn.devices():
        taken = "f16, bf16, f32 or f64" if isinstance(device.target, Apple) else "f16, f32 or f64"
        with pytest.raises(NoCandidate, match=rf"{taken}; got f16, f32, f32"):
            lib.matmul(krn.tensor(a, device=device), krn.tensor(b, device=device))


def test_a_transposed_matmul_operand_is_a_layout_mix_and_exact_on_every_device() -> None:
    rng = np.random.default_rng(5)
    a = rng.integers(-3, 4, size=(4, 5)).astype(np.float32)
    bt = rng.integers(-3, 4, size=(3, 5)).astype(np.float32)
    for device in krn.devices():
        product = lib.matmul(krn.tensor(a, device=device), krn.tensor(bt.T, device=device))
        np.testing.assert_array_equal(product.numpy(), a @ bt.T, err_msg=f"matmul on {device}")
