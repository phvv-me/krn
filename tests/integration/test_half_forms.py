import numpy as np
import pytest
from scipy import special

import krn
from krn import Items, PerformanceWarning

from ..helpers import half_exact
from ..helpers.exact_grid import Grid, mismatches
from ..kernels import half_callers as callers

TABLED = ("gelu", "sigmoid", "silu", "softplus", "sqrt_rd", "sqrt_ru", "sqrt_rz", "recip_rd", "recip_ru", "recip_rz")
ROUNDED = 4
SINGLE_TINY = 1.1754943508222875e-38
ELEMENTARY = ("exp", "log", "sin", "tanh", "atanh", "cbrt", "erf", "rsqrt")
DIRECTED = tuple(f"{operation}_{side}" for operation in ("add", "sub", "mul", "div") for side in ("rd", "ru", "rz"))
FUSED = ("", "rd", "ru", "rz")
GATE = 5


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_directed_root_or_reciprocal_of_a_half_is_exact_toward_its_side_on_every_device(grid: Grid) -> None:
    x = half_exact.codes(grid, 5, 2048)
    wants = {name: half_exact.function(grid, name, x) for name in TABLED[ROUNDED:]}
    for device in krn.devices():
        with device:
            out = np.zeros((len(TABLED), x.size), x.dtype)
            callers.tabled(x, out, launch=Items(x.size))
            keep = half_exact.asked(device, x)
            for row, name in enumerate(TABLED[ROUNDED:], start=ROUNDED):
                wanted = [want for want, kept in zip(wants[name], keep, strict=True) if kept]
                other = mismatches(device, out[row][keep], wanted)
                assert not other, (
                    device.target.arch,
                    grid.__name__,
                    name,
                    other,
                    x[keep][other],
                    out[row][keep][other],
                )


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_an_activation_of_a_half_is_within_one_place_of_its_exact_value_on_every_device(grid: Grid) -> None:
    x = half_exact.codes(grid, 5, 2048)
    wants = {name: np.array(half_exact.function(grid, name, x), grid) for name in TABLED[:ROUNDED]}
    for device in krn.devices():
        with device:
            out = np.zeros((len(TABLED), x.size), x.dtype)
            callers.tabled(x, out, launch=Items(x.size))
            for row, name in enumerate(TABLED[:ROUNDED]):
                held = np.abs(wants[name].astype(np.float64)) >= SINGLE_TINY
                keep = half_exact.asked(device, x, wants[name].astype(np.float64)) & (held | (wants[name] == 0))
                apart = half_exact.places(out[row][keep], list(wants[name][keep]))
                assert apart.max(initial=0) <= 1, (device.target.arch, grid.__name__, name, x[keep][apart > 1][:3])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_an_elementary_function_of_a_half_is_within_the_gate_of_its_exact_value_on_every_device(grid: Grid) -> None:
    x = half_exact.codes(grid, 6, 2048)
    wants = {name: np.array(half_exact.function(grid, name, x), grid) for name in ELEMENTARY}
    for device in krn.devices():
        with device:
            out = np.zeros((len(ELEMENTARY), x.size), x.dtype)
            callers.elementary(x, out, launch=Items(x.size))
            for row, name in enumerate(ELEMENTARY):
                keep = half_exact.asked(device, x, wants[name].astype(np.float64))
                apart = half_exact.places(out[row][keep], list(wants[name][keep]))
                assert apart.max(initial=0) <= GATE, (
                    device.target.arch,
                    grid.__name__,
                    name,
                    x[keep][apart > GATE][:3],
                )


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_directed_operation_of_halves_is_the_exact_result_toward_its_side_on_every_device(grid: Grid) -> None:
    first, second = half_exact.pairs(grid, 7, 1500)
    wants = {name: half_exact.directed(grid, name, first, second) for name in DIRECTED}
    for device in krn.devices():
        with device:
            out = np.zeros((len(DIRECTED), first.size), first.dtype)
            callers.directed(first, second, out, launch=Items(first.size))
            for row, name in enumerate(DIRECTED):
                keep = half_exact.asked(device, first, second, half_exact.plain(name, first, second))
                wanted = [want for want, kept in zip(wants[name], keep, strict=True) if kept]
                other = mismatches(device, out[row][keep], wanted)
                assert not other, (
                    device.target.arch,
                    grid.__name__,
                    name,
                    other,
                    first[keep][other],
                    second[keep][other],
                )


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_fused_product_of_halves_is_one_rounding_of_the_exact_value_on_every_device(grid: Grid) -> None:
    operands = half_exact.triples(grid, 11, 1500)
    wants = {side: half_exact.fused(grid, side, operands) for side in FUSED}
    for device in krn.devices():
        with device:
            out = np.zeros((len(FUSED), operands[0].size), operands[0].dtype)
            callers.fused(*operands, out, launch=Items(operands[0].size))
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
        with device:
            out = np.zeros_like(first)
            callers.lengths(first, second, out, launch=Items(first.size))
            keep = half_exact.asked(device, first, second)
            other = mismatches(device, out[keep], [want for want, kept in zip(wants, keep, strict=True) if kept])
            assert not other, (device.target.arch, grid.__name__, other, first[keep][other], second[keep][other])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_function_with_no_row_for_a_half_computes_through_float32_and_warns_on_every_device(grid: Grid) -> None:
    first, second = np.linspace(0.25, 3.0, 64).astype(grid), np.linspace(3.0, 0.5, 64).astype(grid)
    for device in krn.devices():
        with device:
            out = np.zeros((8, first.size), grid)
            with pytest.warns(PerformanceWarning, match="form on"):
                callers.composed(first, second, out, launch=Items(first.size))
            assert np.isfinite(out.astype(np.float64)).all(), (device.target.arch, grid.__name__, out)


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_special_function_of_a_half_is_within_one_place_of_its_value_on_every_device(grid: Grid) -> None:
    x = np.linspace(0.5, 4.0, 32).astype(grid)
    wide = x.astype(np.float64)
    wants = special.betaln(wide, wide).astype(grid)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            callers.unheld(x, out)
            apart = half_exact.places(out, list(wants))
            assert apart.max() <= 1, (device.target.arch, grid.__name__, x[apart > 1], out[apart > 1], wants[apart > 1])
