"""The forms a complex value takes beside its operators and functions, on every device `krn.devices()` lists: tiles, the
explicit conversions, a scalar parameter, a Python number as an operand and the reductions of a whole tensor.

Each form is checked against NumPy's result for the same operands. A function of a tile is the function of each
element, so it is held to the bound its scalar form has in `test_math_complex.py`. A conversion that would drop the
imaginary part is refused by name, and `c128` is refused by name where the target has no 64-bit float."""

import numpy as np
import pytest

import krn
from krn import Feature, Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.errors import CaptureError, ConstantOverflowError, TargetError

SIDE = 8  # the side of the tile the kernels below take


@kernel
def tiles(a: Matrix[T.c64], b: Matrix[T.c64], out: Matrix[T.c64], size: Matrix[T.f32], flag: Matrix[T.u1]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = math.exp(a[rows, cols]) * b[rows, cols] + math.sqrt(a[rows, cols])
    size[rows, cols] = math.abs(a[rows, cols]) + a[rows, cols].real
    flag[rows, cols] = math.isfinite(a[rows, cols])


@kernel
def real_tile(a: Matrix[T.f32], infinite: Matrix[T.u1], finite: Matrix[T.u1], length: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 8)
    infinite[rows, cols] = math.isinf(a[rows, cols])
    finite[rows, cols] = math.isfinite(a[rows, cols])
    length[rows, cols] = math.hypot(a[rows, cols], a[rows, cols] * 2.0)


@kernel
def lifted(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.c64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.c64) * T.c64(0.0, 1.0) + n[i].to(T.c64)


@kernel
def widened(x: Vector[T.c64], wide: Vector[T.c128], back: Vector[T.c64]) -> None:
    for i in items(x.shape[0]):
        wide[i] = x[i].to(T.c128) * x[i].to(T.c128)
        back[i] = wide[i].to(T.c64)


@kernel
def dropped(x: Vector[T.c64], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def scaled(x: Vector[T.c64], w: T.c64, out: Vector[T.c64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * w


@kernel
def with_numbers(x: Vector[T.c64], out: Vector[T.c64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.pow(x[i], 2.0) + x[i] * 2 - 1.5


@kernel
def reduced(x: Vector[T.c64], out: Vector[T.c64]) -> None:
    out[0] = x.sum()
    out[1] = x.mean()


@kernel
def multiplied(x: Vector[T.c64], out: Vector[T.c64]) -> None:
    out[0] = x.prod()


@kernel
def literals(z: Vector[T.c64], x: Vector[T.f32], out: Matrix[T.c64]) -> None:
    """Each row of `out` is one place a complex literal stands.

    The places are beside a complex value, beside a float, alone in a store, and in a call."""
    for i in items(z.shape[0]):
        out[0, i] = z[i] * 1j
        out[1, i] = (2 + 3j) - z[i]
        out[2, i] = x[i] * 1j + 0.5
        out[3, i] = -1j
        out[4, i] = math.pow(z[i], 0.5j)
        out[5, i] = z[i] / (1 - 1j) + 2j * 2


@kernel
def read_back(z: Vector[T.c64], x: Vector[T.f32], out: Matrix[T.f32]) -> None:
    """The angle and the parts of a complex value in rows 0 and 1, and of a real one in rows 2 and 3."""
    for i in items(z.shape[0]):
        out[0, i] = math.angle(z[i])
        out[1, i] = math.real(z[i]) + math.imag(z[i])
        out[2, i] = math.angle(x[i])
        out[3, i] = math.real(x[i]) + math.imag(x[i])


@kernel
def at_the_ends(z: Vector[T.c64], w: Vector[T.c64], out: Matrix[T.c64]) -> None:
    """The root, the logarithm and the inverse tangent of `z` in rows 0 to 2, and `math.div(z, w)` in row 3."""
    for i in items(z.shape[0]):
        out[0, i] = math.sqrt(z[i])
        out[1, i] = math.log(z[i])
        out[2, i] = math.atanh(z[i])
        out[3, i] = math.div(z[i], w[i])


@kernel
def of_two(z: Vector[T.c64], w: Vector[T.c64], out: Matrix[T.c64]) -> None:
    """The functions of 2 or 3 complex operands and the 2 that give a pair, one a row of `out`."""
    for i in items(z.shape[0]):
        out[0, i] = math.xlogy(z[i], w[i])
        out[1, i] = math.xlog1py(z[i], w[i])
        out[2, i] = math.float_power(z[i], w[i])
        out[3, i] = math.fma(z[i], w[i], z[i])
        sine, cosine = math.sincos(z[i])
        out[4, i] = sine + cosine * 2.0
        turned_sine, turned_cosine = math.sincospi(z[i])
        out[5, i] = turned_sine + turned_cosine * 2.0


@kernel
def endless_literal(out: Vector[T.c64]) -> None:
    for i in items(out.shape[0]):
        out[i] = 1e999j


@kernel
def compared(z: Vector[T.c64], w: Vector[T.c64], flag: Matrix[T.u1], replaced: Matrix[T.c64]) -> None:
    for i in items(z.shape[0]):
        flag[0, i] = z[i] == w[i]
        flag[1, i] = z[i] != w[i]
        flag[2, i] = z[i] == 1j
        flag[3, i] = (9007199254740992.0 + 0j) == 9007199254740993  # 2**53 beside the integer above it
        replaced[0, i] = math.replace_eq(z[i], w[i], z[i] + w[i])
        replaced[1, i] = math.replace_ne(z[i], w[i], z[i] - w[i])
        replaced[2, i] = math.replace_nan(z[i], w[i])


@kernel
def folded_past_the_type(out: Vector[T.c64]) -> None:
    for i in items(out.shape[0]):
        out[i] = 2 * 1e308j


@kernel
def chosen(flag: Vector[T.u1], out: Vector[T.c64]) -> None:
    for i in items(out.shape[0]):
        out[i] = 1j if flag[i] else 2 - 3j


@kernel
def literal_in_a_float(x: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        x[i] = 1j


def values(count: int, seed: int = 2) -> np.ndarray:
    """A seeded array of dtype complex64 and shape (count,), with normal parts."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(count) + 1j * rng.standard_normal(count)).astype(np.complex64)


def test_a_function_of_a_complex_tile_is_the_function_of_each_element_on_every_device() -> None:
    a, b = values(SIDE * SIDE).reshape(SIDE, SIDE), values(SIDE * SIDE, 3).reshape(SIDE, SIDE)
    a[0, :3] = [complex(np.inf, 1), complex(1, np.nan), complex(-0.0, 2)]
    wide = a.astype(np.complex128)
    with np.errstate(all="ignore"):
        want = np.exp(wide) * b + np.sqrt(wide)
        size = np.abs(wide) + wide.real
    kept = np.isfinite(a)
    for device in krn.devices():
        out, got_size, flag = np.zeros_like(a), np.zeros((SIDE, SIDE), np.float32), np.zeros((SIDE, SIDE), np.bool_)
        tiles[device](a, b, out, got_size, flag)
        assert np.array_equal(flag, kept), device.target.arch
        assert np.allclose(out[kept], want[kept], rtol=4e-6, atol=0), device.target.arch
        # the modulus and a negative real part cancel, so the bound is in units of the modulus, not of the sum
        assert np.allclose(got_size[kept], size[kept], rtol=0, atol=2e-6 * np.abs(wide[kept])), device.target.arch
        assert np.isinf(got_size[0, 0]) and np.isnan(got_size[0, 1]), (device.target.arch, got_size[0, :2])


def test_a_test_of_a_real_tile_is_a_tile_of_answers_on_every_device() -> None:
    values_in = np.random.default_rng(4).standard_normal((SIDE, SIDE)).astype(np.float32)
    values_in[0, :4] = [np.inf, -np.inf, np.nan, 0.0]
    with np.errstate(all="ignore"):
        length = np.hypot(values_in.astype(np.float64), 2.0 * values_in.astype(np.float64))
    for device in krn.devices():
        infinite, finite = np.zeros((SIDE, SIDE), np.bool_), np.zeros((SIDE, SIDE), np.bool_)
        got = np.zeros_like(values_in)
        real_tile[device](values_in, infinite, finite, got)
        assert np.array_equal(infinite, np.isinf(values_in)), device.target.arch
        assert np.array_equal(finite, np.isfinite(values_in)), device.target.arch
        assert np.allclose(got, length, rtol=1e-6, atol=0, equal_nan=True), device.target.arch


def test_a_real_value_converts_to_the_complex_value_with_a_zero_imaginary_part_on_every_device() -> None:
    x = np.array([0.0, -0.0, 1.5, -2.0, np.inf, 3.0e38, 1e-30, 7.0], np.float32)
    n = np.array([0, 1, -1, 2**24, -(2**31), 2**31 - 1, 5, -7], np.int32)
    want = np.empty(x.size, np.complex64)
    # x i + n, part by part: the real part is x * 0 - 0 * 1 + n, and the imaginary part x * 1 + 0 * 0 + 0
    with np.errstate(all="ignore"):
        want.real = x * np.float32(0) - np.float32(0) * np.float32(1) + n.astype(np.float32)
        want.imag = x * np.float32(1) + np.float32(0) * np.float32(0) + np.float32(0)
    for device in krn.devices():
        out = np.zeros(x.size, np.complex64)
        lifted[device](x, n, out)
        assert np.array_equal(out, want, equal_nan=True), (device.target.arch, out, want)


def test_a_complex_value_converts_between_widths_where_the_target_has_both_on_every_device() -> None:
    x = values(256)
    for device in krn.devices():
        wide, back = np.zeros(x.size, np.complex128), np.zeros_like(x)
        if Feature.FLOAT64 not in device.target.features:
            with pytest.raises(TargetError, match="64-bit float"):
                widened[device](x, wide, back)
            continue
        widened[device](x, wide, back)
        square = x.astype(np.complex128) ** 2
        assert np.allclose(wide, square, rtol=1e-15, atol=1e-300), device.target.arch
        assert np.array_equal(back, wide.astype(np.complex64)), device.target.arch


def test_a_conversion_that_would_drop_the_imaginary_part_is_refused_by_name_on_every_device() -> None:
    x = values(4)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"a c64 value does not convert to f32.*`\.real`"):
            dropped[device](x, np.zeros(4, np.float32))


@pytest.mark.parametrize("factor", [np.complex64(2 - 1j), 2 - 1j, 2.5, 3], ids=["complex64", "complex", "float", "int"])
def test_a_complex_scalar_parameter_takes_a_complex_or_a_real_number_on_every_device(
    factor: np.complex64 | complex | float,
) -> None:
    x = values(64)
    want = x * np.complex64(factor)
    for device in krn.devices():
        out = np.zeros_like(x)
        scaled[device](x, factor, out)
        assert np.allclose(out, want, rtol=1e-6, atol=1e-7), (device.target.arch, factor)


def test_a_python_number_beside_a_complex_value_is_its_real_part_on_every_device() -> None:
    x = values(512)
    wide = x.astype(np.complex128)
    want = wide**2 + wide * 2 - 1.5
    for device in krn.devices():
        out = np.zeros_like(x)
        with_numbers[device](x, out)
        assert np.allclose(out, want, rtol=2e-5, atol=2e-6), device.target.arch


def test_the_sum_the_mean_and_the_product_of_a_complex_tensor_match_numpy_on_every_device() -> None:
    x = values(4096)
    few = values(12, 5)
    wide = x.astype(np.complex128)
    for device in krn.devices():
        out = np.zeros(2, np.complex64)
        reduced[device](x, out)
        assert np.allclose(out, [wide.sum(), wide.mean()], rtol=1e-4, atol=1e-4), (device.target.arch, out)
        product = np.zeros(1, np.complex64)
        multiplied[device](few, product)
        assert np.allclose(product[0], few.astype(np.complex128).prod(), rtol=1e-5, atol=0), device.target.arch


def test_a_complex_literal_takes_the_type_of_the_value_beside_it_on_every_device() -> None:
    z, x = values(256), np.random.default_rng(8).standard_normal(256).astype(np.float32)
    wide = z.astype(np.complex128)
    wants = [wide * 1j, (2 + 3j) - wide, x * 1j + 0.5, np.full(256, -1j), wide**0.5j, wide / (1 - 1j) + 4j]
    for device in krn.devices():
        out = np.zeros((len(wants), z.size), np.complex64)
        literals[device](z, x, out)
        for row, want in enumerate(wants):
            assert np.allclose(out[row], want, rtol=2e-5, atol=2e-6), (device.target.arch, row)
        with pytest.raises(CaptureError, match="cannot store complex into f32"):
            literal_in_a_float[device](x.copy())


def test_the_angle_and_the_parts_of_a_number_match_numpy_on_every_device() -> None:
    z = np.array([1 + 1j, -1 + 0j, complex(-1, -0.0), 0j, 3 - 4j, complex(np.inf, 1), 1j, -2j], np.complex64)
    x = np.array([1.0, -1.0, 0.0, -0.0, 3.0, -np.inf, 2.5, np.nan], np.float32)
    wants = [np.angle(z), z.real + z.imag, np.angle(x.astype(np.float64)), x]
    for device in krn.devices():
        out = np.zeros((len(wants), z.size), np.float32)
        read_back[device](z, x, out)
        for row, want in enumerate(wants):
            assert np.allclose(out[row], want, rtol=1e-6, atol=1e-7, equal_nan=True), (
                device.target.arch,
                row,
                out[row],
            )


def test_a_finite_complex_value_near_the_ends_of_its_type_keeps_a_finite_result_on_every_device() -> None:
    top = float(np.finfo(np.float32).max)
    # 2 parts at the largest float, a part at the smallest normal one, and a point beside the branch point of atanh
    z = np.array(
        [complex(top, top), complex(top, -1.0), complex(2e-38, 2e-38), complex(1.0, 1e-30), 2 + 1j], np.complex64
    )
    divisor = np.array([3 - 1j, 1 + 2j, 1 + 1j, 2 - 2j, 1 - 1j], np.complex64)
    wide = z.astype(np.complex128)
    with np.errstate(all="ignore"):
        quotient = (z / divisor).astype(
            np.complex128
        )  # Smith's division in complex64, as NumPy divides: it may overflow
    wants = [np.sqrt(wide), np.log(wide), np.arctanh(wide), quotient]
    for device in krn.devices():
        out = np.zeros((len(wants), z.size), np.complex64)
        at_the_ends[device](z, divisor, out)
        for row, want in enumerate(wants):
            kept = np.isfinite(want) & (np.abs(want) < top)  # an infinity of the type's own division is not this test
            assert np.allclose(out[row][kept], want[kept], rtol=2e-5, atol=0), (device.target.arch, row, out[row], want)
        with pytest.raises(ConstantOverflowError, match="complex literal has a part beyond every float type"):
            endless_literal[device](np.zeros(2, np.complex64))
        with pytest.raises(ConstantOverflowError, match="of 2 complex literals has a part beyond every float type"):
            folded_past_the_type[device](np.zeros(2, np.complex64))


def test_two_complex_values_are_equal_when_both_parts_are_on_every_device() -> None:
    nan = np.nan
    z = np.array(
        [1 + 2j, 1 + 2j, 1j, complex(nan, 1), complex(1, nan), complex(-0.0, 0.0), 3 - 1j, complex(np.inf, 1)],
        np.complex64,
    )
    # the zeros of z and w differ in the sign of each part, and are equal
    w = np.array(
        [1 + 2j, 1 - 2j, 1j, complex(nan, 1), 1 + 0j, complex(0.0, -0.0), 3 - 1j, complex(np.inf, 1)], np.complex64
    )
    equal = z == w
    with np.errstate(invalid="ignore"):
        wants = [np.where(equal, z + w, z), np.where(~equal, z - w, z), np.where(np.isnan(z), w, z)]
    for device in krn.devices():
        flag, replaced = np.ones((4, z.size), np.bool_), np.zeros((3, z.size), np.complex64)
        compared[device](z, w, flag, replaced)
        assert np.array_equal(flag[0], equal) and np.array_equal(flag[1], ~equal), (device.target.arch, flag)
        assert np.array_equal(flag[2], z == 1j) and not flag[3].any(), (device.target.arch, flag[2], flag[3])
        for row, want in enumerate(wants):
            assert np.array_equal(replaced[row], want, equal_nan=True), (device.target.arch, row, replaced[row], want)


def test_a_conditional_of_2_complex_literals_takes_the_type_it_is_stored_in_on_every_device() -> None:
    flag = np.array([True, False, True], np.bool_)
    for device in krn.devices():
        out = np.zeros(3, np.complex64)
        chosen[device](flag, out)
        assert np.array_equal(out, np.array([1j, 2 - 3j, 1j], np.complex64)), (device.target.arch, out)


def test_a_function_of_two_complex_values_matches_numpy_on_every_device() -> None:
    z, w = values(400), values(400, 9)
    z[0] = 0  # x ln y is zero where x is, whatever y is
    wide, other = z.astype(np.complex128), w.astype(np.complex128)
    with np.errstate(all="ignore"):
        wants = [
            np.where(wide == 0, 0, wide * np.log(other)),
            np.where(wide == 0, 0, wide * np.log1p(other)),
            wide**other,
            wide * other + wide,
            np.sin(wide) + 2 * np.cos(wide),
            np.sin(np.pi * wide) + 2 * np.cos(np.pi * wide),
        ]
    for device in krn.devices():
        out = np.zeros((len(wants), z.size), np.complex64)
        of_two[device](z, w, out)
        for row, want in enumerate(wants):
            kept = np.isfinite(want)  # a zero base under an exponent with no positive real part has no finite power
            assert np.allclose(out[row][kept], want[kept], rtol=2e-5, atol=2e-5), (device.target.arch, row)
