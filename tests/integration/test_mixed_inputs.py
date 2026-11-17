"""Mixed inputs on every device `krn.devices()` lists, by the rule of roadmap/01-language/mixed-inputs.md. A layout mix
is a view of the same values, so it is accepted and exact: a transposed view and a strided slice add to a contiguous
array. A precision mix changes the numbers, so it is refused by name, at capture, before any device work."""

import numpy as np
import pytest

import krn
from krn import Matrix, items, kernel, lib
from krn import types as T
from krn.errors import CaptureError
from krn.lib.candidates import NoCandidate


@kernel
def add_same(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(a):
        out[i, j] = a[i, j] + b[i, j]


@kernel
def add_mixed(a: Matrix[T.f16], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(a):
        out[i, j] = a[i, j] + b[i, j]


def test_a_transposed_and_a_strided_view_add_exactly_on_every_device() -> None:
    rng = np.random.default_rng(3)
    other = rng.integers(-4, 5, size=(5, 7)).astype(np.float32)
    wide = rng.integers(-4, 5, size=(7, 10)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros((5, 7), np.float32)
        add_same[device](other, wide.T[:5, :7], out)
        np.testing.assert_array_equal(out, other + wide.T[:5, :7], err_msg=f"transposed view on {device}")
        strided = wide[:, ::2][:5]
        assert not strided.flags.c_contiguous
        out = np.zeros((5, 5), np.float32)
        add_same[device](other[:, :5].copy(), strided, out)
        np.testing.assert_array_equal(out, other[:, :5] + strided, err_msg=f"strided view on {device}")


def test_a_precision_mix_is_refused_by_name_on_every_device() -> None:
    a16 = np.ones((2, 3), np.float16)
    b32 = np.ones((2, 3), np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"dtype mismatch in `\+`: f16 and f32"):
            add_mixed[device](a16, b32, np.zeros((2, 3), np.float32))


def test_a_matmul_of_f16_by_f32_is_refused_by_name_and_names_the_dtypes_on_every_device() -> None:
    a = np.ones((4, 5), np.float16)
    b = np.ones((5, 3), np.float32)
    for device in krn.devices():
        with pytest.raises(NoCandidate, match=r"all dtypes must be the same f16, f32 or f64; got f16, f32, f32"):
            lib.matmul(krn.tensor(a, device=device), krn.tensor(b, device=device))


def test_a_transposed_matmul_operand_is_a_layout_mix_and_exact_on_every_device() -> None:
    rng = np.random.default_rng(5)
    a = rng.integers(-3, 4, size=(4, 5)).astype(np.float32)
    bt = rng.integers(-3, 4, size=(3, 5)).astype(np.float32)
    for device in krn.devices():
        product = lib.matmul(krn.tensor(a, device=device), krn.tensor(bt.T, device=device))
        np.testing.assert_array_equal(product.numpy(), a @ bt.T, err_msg=f"matmul on {device}")
