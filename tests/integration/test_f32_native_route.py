"""An f32 dot under reproducibility native stays within the f32 dot bound of NumPy float64 on every device
`krn.devices()` lists. Under repeatable it stays on the per-element fma fold, which is bit-identical across two tilings.
Under portable the dot is refused by name on every device: the roadmap's PORTABLE contract refuses opaque accumulation
(apple_m4's simdgroup entry) and an accumulate with no shared algorithm (neon). The f32 matrix route itself is read from
explain() by the probe, since the route is a choice of the target and not a property of the result."""

import numpy as np
import pytest

import krn
from krn import Const, Portable, Reproducibility, T, block, configure, empty, kernel, pipelined, struct, zeros
from krn.errors import TargetError


@struct
class Tiling:
    bm: Const[int] = 32
    bn: Const[int] = 32
    bk: Const[int] = 16


@struct
class Small:
    bm: Const[int] = 16
    bn: Const[int] = 16
    bk: Const[int] = 32


@kernel
def product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def product_small(t: Small, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def bound_ratio(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    exact = a.astype(np.float64) @ b.astype(np.float64)
    bound = a.shape[1] * 2.0**-24 * (np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64)))
    return float(np.max(np.abs(c.astype(np.float64) - exact) / np.maximum(bound, 1e-300)))


def operands() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    return rng.standard_normal((256, 256)).astype(np.float32), rng.standard_normal((256, 256)).astype(np.float32)


def test_native_f32_dot_is_within_the_f32_bound_on_every_device() -> None:
    a, b = operands()
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.NATIVE):
            c = product(Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
        assert bound_ratio(c, a, b) <= 1, device


def test_repeatable_f32_dot_is_bit_identical_across_tilings_on_every_device() -> None:
    a, b = operands()
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.REPEATABLE):
            big = product(Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
            small = product_small(Small(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
        np.testing.assert_array_equal(big, small, err_msg=f"repeatable across tilings on {device}")


def test_portable_f32_dot_is_refused_by_name_on_every_device() -> None:
    a, b = operands()
    for device in krn.devices():
        portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
        with (
            configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
            pytest.raises(TargetError, match="accumulate"),
        ):
            product(Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
