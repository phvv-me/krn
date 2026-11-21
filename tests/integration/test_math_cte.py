"""`krn.math.cte` gives a constant at the precision of the type that asks: rounded once to a float type, on the
host and as a constant of a kernel, where it takes the type of the operand beside it as a literal does, and times a
power of two as an integer. mpmath at 200 bits is the reference,
placed on the grid of each type by comparing fractions (tests/helpers/exact_grid.py)."""

from collections.abc import Callable

import ml_dtypes
import mpmath
import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.math import cte

from ..helpers import exact_grid, half_exact
from ..helpers.exact_grid import Grid

GRIDS = ((T.f16, np.float16), (T.bf16, ml_dtypes.bfloat16), (T.f32, np.float32))
EXACT: dict[str, Callable[[], mpmath.mpf]] = {
    "pi": lambda: +mpmath.pi,
    "tau": lambda: 2 * mpmath.pi,
    "e": lambda: +mpmath.e,
    "ln2": lambda: mpmath.log(2),
    "ln10": lambda: mpmath.log(10),
    "log2e": lambda: 1 / mpmath.log(2),
    "log10e": lambda: 1 / mpmath.log(10),
    "log2_10": lambda: mpmath.log(10, 2),
    "log10_2": lambda: mpmath.log(2, 10),
    "sqrt2": lambda: mpmath.sqrt(2),
    "sqrt1_2": lambda: mpmath.sqrt(mpmath.mpf(1) / 2),
}


@kernel
def scaled[F: T.fp](x: Vector[F], out: Vector[F], bare: Vector[F], places: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * cte.log2e[x.dtype]
        bare[i] = x[i] * cte.log2e
        places[i] = cte.ln2.scaled(62)


@pytest.mark.parametrize(("dtype", "grid"), GRIDS)
def test_a_constant_indexed_by_a_float_type_is_the_exact_value_rounded_once(dtype: type[T.fp], grid: Grid) -> None:
    with mpmath.workprec(200):
        for name, exact in EXACT.items():
            value = half_exact._fraction(exact())
            assert getattr(cte, name)[dtype].value == exact_grid.nearest(value, grid), (name, grid.__name__)
            assert getattr(cte, name)[T.f64].value == float(exact()), name


def test_a_scaled_constant_is_the_exact_value_times_a_power_of_two_as_an_integer() -> None:
    with mpmath.workprec(200):
        for name, exact in EXACT.items():
            for places in (31, 52, 62):
                assert getattr(cte, name).scaled(places) == int(mpmath.nint(mpmath.ldexp(exact(), places))), name


@pytest.mark.parametrize(("dtype", "grid"), GRIDS)
def test_a_kernel_reads_a_constant_in_the_type_of_its_operand_on_every_device(dtype: type[T.fp], grid: Grid) -> None:
    x = np.ones(3, grid)
    for device in krn.devices():
        out, bare, places = np.zeros(3, grid), np.zeros(3, grid), np.zeros(3, np.uint64)
        scaled[device](x, out, bare, places)
        assert (out == grid(cte.log2e[dtype].value)).all(), (device.target.arch, grid.__name__, out)
        assert (bare == out).all(), (device.target.arch, grid.__name__, bare)
        assert (places == cte.ln2.scaled(62)).all(), (device.target.arch, places)
