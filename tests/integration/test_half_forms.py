"""A half precision value computes in its own type where its device has no instruction for a function.

`f16` and `bf16` take the functions of one value from a table of every code of the type, built when the kernel is
captured: the activations `gelu`, `sigmoid`, `silu` and `softplus`, the elementary functions, and the modes of `sqrt`
and `recip`. The sum, the difference, the product and the quotient rounded toward a side are the result of the type
stepped by the sign of its exact residual, and the fused product and `hypot` are one rounding of the exact value
on the integers of the bits. Each is held here on every device `krn.devices()` lists against the exact value
placed on the grid of the type by comparing fractions (tests/helpers/half_exact.py): equal bit for bit, the sign
of a zero included. The
Apple GPU has its own `f16` form of the elementary functions, which the math table bounds, so those are held to
their tables on the other devices and in `bf16`. A target that flushes subnormals is not asked for a subnormal
operand or result.

A function with none of these forms runs its own body in the half type, or a body built from the functions the type
has (`sinpi`, `atan2`, `pow`): its kernel holds no wider float, and the math table bounds its error. One whose body
does not hold in a half, such as `betaln`, is refused by name with the conversion to write."""

import numpy as np
import pytest

import krn
from krn import Items
from krn.debug import capture
from krn.errors import TargetError
from krn.facts.targets import Apple
from krn.runtime.host import Device

from ..helpers import half_exact
from ..helpers.exact_grid import Grid, mismatches
from ..kernels import half_callers as callers

TABLED = ("gelu", "sigmoid", "silu", "softplus", "sqrt_rd", "sqrt_ru", "sqrt_rz", "recip_rd", "recip_ru", "recip_rz")
ELEMENTARY = ("exp", "log", "sin", "tanh", "atanh", "cbrt", "erf", "rsqrt")
DIRECTED = tuple(f"{operation}_{side}" for operation in ("add", "sub", "mul", "div") for side in ("rd", "ru", "rz"))
FUSED = ("", "rd", "ru", "rz")


def has_its_own(device: Device, grid: Grid) -> bool:
    """Whether a device has its own form of the elementary functions in the half type of `grid`."""
    return grid is np.float16 and isinstance(device.target, Apple)


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_function_of_a_half_with_no_instruction_is_its_exact_value_rounded_once_on_every_device(grid: Grid) -> None:
    x = half_exact.codes(grid, 5, 2048)
    wants = {name: half_exact.function(grid, name, x) for name in TABLED}
    for device in krn.devices():
        out = np.zeros((len(TABLED), x.size), x.dtype)
        callers.tabled[device](x, out, launch=Items(x.size))
        keep = half_exact.asked(device, x)
        for row, name in enumerate(TABLED):
            wanted = [want for want, kept in zip(wants[name], keep, strict=True) if kept]
            other = mismatches(device, out[row][keep], wanted)
            assert not other, (device.target.arch, grid.__name__, name, other, x[keep][other], out[row][keep][other])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_an_elementary_function_of_a_half_reads_its_table_where_the_device_has_no_form(grid: Grid) -> None:
    x = half_exact.codes(grid, 6, 2048)
    wants = {name: half_exact.function(grid, name, x) for name in ELEMENTARY}
    for device in (device for device in krn.devices() if not has_its_own(device, grid)):
        out = np.zeros((len(ELEMENTARY), x.size), x.dtype)
        callers.elementary[device](x, out, launch=Items(x.size))
        keep = half_exact.asked(device, x)
        for row, name in enumerate(ELEMENTARY):
            wanted = [want for want, kept in zip(wants[name], keep, strict=True) if kept]
            other = mismatches(device, out[row][keep], wanted)
            assert not other, (device.target.arch, grid.__name__, name, other, x[keep][other], out[row][keep][other])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_directed_operation_of_halves_is_the_exact_result_toward_its_side_on_every_device(grid: Grid) -> None:
    first, second = half_exact.pairs(grid, 7, 1500)
    wants = {name: half_exact.directed(grid, name, first, second) for name in DIRECTED}
    for device in krn.devices():
        out = np.zeros((len(DIRECTED), first.size), first.dtype)
        callers.directed[device](first, second, out, launch=Items(first.size))
        for row, name in enumerate(DIRECTED):
            keep = half_exact.asked(device, first, second, half_exact.plain(name, first, second))
            wanted = [want for want, kept in zip(wants[name], keep, strict=True) if kept]
            other = mismatches(device, out[row][keep], wanted)
            assert not other, (device.target.arch, grid.__name__, name, other, first[keep][other], second[keep][other])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_fused_product_of_halves_is_one_rounding_of_the_exact_value_on_every_device(grid: Grid) -> None:
    operands = half_exact.triples(grid, 11, 1500)
    wants = {side: half_exact.fused(grid, side, operands) for side in FUSED}
    for device in krn.devices():
        out = np.zeros((len(FUSED), operands[0].size), operands[0].dtype)
        callers.fused[device](*operands, out, launch=Items(operands[0].size))
        keep = half_exact.asked(device, *operands, half_exact.plain("fma", *operands))
        for row, side in enumerate(FUSED):
            wanted = [want for want, kept in zip(wants[side], keep, strict=True) if kept]
            other = mismatches(device, out[row][keep], wanted)
            triple = [part[keep][other] for part in operands]
            assert not other, (device.target.arch, grid.__name__, side or "rn", other, triple)


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_the_length_of_2_halves_is_the_exact_root_rounded_once_on_every_device(grid: Grid) -> None:
    first, second = half_exact.pairs(grid, 13, 1500)
    wants = half_exact.length(grid, first, second)
    for device in krn.devices():
        out = np.zeros_like(first)
        callers.lengths[device](first, second, out, launch=Items(first.size))
        keep = half_exact.asked(device, first, second)
        other = mismatches(device, out[keep], [want for want, kept in zip(wants, keep, strict=True) if kept])
        assert not other, (device.target.arch, grid.__name__, other, first[keep][other], second[keep][other])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_function_with_no_row_is_computed_in_the_half_type_itself_on_every_device(grid: Grid) -> None:
    first, second = np.linspace(0.25, 3.0, 64).astype(grid), np.linspace(3.0, 0.5, 64).astype(grid)
    for device in krn.devices():
        out = np.zeros((8, first.size), grid)
        held = {str(var.type) for var in capture(callers.composed, first, second, out, target=device).locals}
        assert not held & {"f32", "f64"}, (device.target.arch, grid.__name__, sorted(held))
        callers.composed[device](first, second, out, launch=Items(first.size))
        assert np.isfinite(out.astype(np.float64)).all(), (device.target.arch, grid.__name__, out)


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_function_whose_body_does_not_hold_in_a_half_names_the_conversion_on_every_device(grid: Grid) -> None:
    x = np.ones(4, grid)
    for device in krn.devices():
        with pytest.raises(TargetError, match=r"betaln has no \w+ form") as refusal:
            callers.unheld[device](x, np.zeros_like(x))
        assert ".to(T.f32)" in str(refusal.value), (device.target.arch, str(refusal.value))
