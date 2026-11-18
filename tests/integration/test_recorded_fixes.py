"""Recorded basic-math fixes on every device `krn.devices()` lists. GELU in float32 is the exact Gaussian form,
checked against Python's erf in float64, and a half operand is refused with the conversion to write, since a half
has no form of it. A call's operands are evaluated once: a helper that counts
its calls runs once per element. A target that flushes subnormals warns once per site over repeated launches. An
f32 product on a target without a matrix unit takes the scalar fallback, which fuses each product:
1 * -1 + (1 + 2**-23) * (1 - 2**-23) is -2**-46 when fused and 0 when each product rounds first.
The matrix route is checked by its route only, since the matrix unit's rounding is not promised. The ragged mean
is in test_empty_mean.py and the single rounding of math.fma in test_fma_boundary.py."""

import math
import warnings

import numpy as np
import pytest

import krn
from krn import Const, Vector, block, empty, items, kernel, pipelined, struct, zeros
from krn import math as kmath
from krn import types as T
from krn.errors import PrecisionWarning, TargetError
from krn.facts.targets import Dtype as Token

GRID = np.linspace(-4.0, 4.0, 33)


@kernel
def gelu32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.gelu(x[i])


@kernel
def gelu16(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.gelu(x[i])


def bump(c, i):
    c[i] = c[i] + 1.0
    return c[i]


@kernel
def fused_with_counter(c: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.fma(bump(c, i), x[i], 1.0)


@kernel
def maximum_with_counter(c: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.max(bump(c, i), x[i])


@kernel
def exp_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.exp(x[i])


@struct
class Tiling:
    bm: Const[int] = 32
    bn: Const[int] = 32
    bk: Const[int] = 16


@kernel
def product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def exact_gelu(x: np.ndarray) -> np.ndarray:
    return np.array([0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in x.astype(np.float64)])


def test_gelu_is_the_exact_gaussian_form_in_float32_and_names_the_conversion_for_a_half() -> None:
    x16 = GRID.astype(np.float16)
    for device in krn.devices():
        out = np.zeros(GRID.size, np.float32)
        gelu32[device](GRID.astype(np.float32), out)
        np.testing.assert_allclose(
            out, exact_gelu(GRID.astype(np.float32)), rtol=2**-19, atol=2**-22, err_msg=str(device.target.arch)
        )

        # a half has no form of gelu: krn computes no function in float32 for its caller
        with pytest.raises(TargetError, match="gelu has no f16 form") as refusal:
            gelu16[device](x16, np.zeros(GRID.size, np.float16))
        assert ".to(T.f32)" in str(refusal.value), (device.target.arch, str(refusal.value))


def test_each_operand_call_runs_once_per_element_on_every_device() -> None:
    x = np.full(4, 2.0, np.float32)
    for device in krn.devices():
        for name, kernel_fn, want in (("fma", fused_with_counter, 3.0), ("max", maximum_with_counter, 2.0)):
            counter, out = np.zeros(4, np.float32), np.zeros(4, np.float32)
            kernel_fn[device](counter, x, out)
            np.testing.assert_array_equal(counter, np.ones(4, np.float32), err_msg=f"{name} {device.target.arch}")
            np.testing.assert_array_equal(out, np.full(4, want, np.float32), err_msg=f"{name} {device.target.arch}")


def test_a_flushing_site_warns_once_over_repeated_launches_and_a_clean_target_never_warns() -> None:
    x = np.array([1e-40, 1.0], np.float32)
    for device in krn.devices():
        flushes = "exp" in (device.target.denormal_flushes or {})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                exp_of[device](x, np.zeros(2, np.float32))
        messages = [
            str(w.message)
            for w in caught
            if issubclass(w.category, PrecisionWarning) and "exp flushes" in str(w.message)
        ]
        assert len(messages) == (1 if flushes else 0), (device.target.arch, messages)


def test_an_f32_product_on_a_target_without_a_matrix_unit_fuses_each_product_on_every_device() -> None:
    a = np.array([[-1.0, 1.0 + 2.0**-23]], np.float32)
    b = np.array([[1.0], [1.0 - 2.0**-23]], np.float32)
    fused = np.float32(-(2.0**-46))
    for device in krn.devices():
        # the unit takes this product where the target lists float32 operands into a float32 accumulator: Apple's
        # simdgroup matrix does, and NVIDIA's takes halves, bytes and float64, so a card folds a float32 product
        matrix_unit = (Token("f32"), Token("f32"), Token("f32")) in device.target.tensor_core
        with krn.configure(device=device.token):
            da, db = krn.tensor(a, device=device), krn.tensor(b, device=device)
            route = [row[1] for row in product.explain(Tiling(), da, db).decisions if row[0].startswith("dot")]
            c = product(Tiling(), da, db).numpy()[0, 0]
        if matrix_unit:
            assert route == ["mma"], (device.target.arch, route)
            assert abs(float(c)) <= 2.0**-23, (device.target.arch, c)
        else:
            assert route == ["fma"], (device.target.arch, route)
            assert c == fused, (device.target.arch, c, fused)
