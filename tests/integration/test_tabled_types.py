"""A float of 8 bits or fewer computes in its own type on every device.

`f8e4m3fn`, `f8e5m2`, `f6e2m3`, `f6e3m2` and `f4e2m1` take `+ - * /`, the comparisons and the basic functions of
`krn.math`, each read from a table of every code that capture builds. Every operand is tried: all pairs of codes for
an operator, all codes for a function of one value, and all pairs of the 6-bit and 4-bit types, with a seeded sample
of the 8-bit ones, for a function of 2. Two references judge a result. The first is the device itself by another
route: the operands converted to `f32`, the operation there, and the result converted back, which is the rounding of
the exact value wherever float32 holds it exactly or to more than twice the digits of the type, so the 2 routes agree
bit for bit. The second is mpmath at 200 bits, placed on the grid of the type by comparing exact values, with the
grid read from ml_dtypes: a tie goes to the even code and a value past the range to the largest finite one. NumPy
gives the special values and the sign of a zero. A tile computes each element as a scalar does, and so does an
element loaded from a vector packed 2 codes to a byte (`f4e2m1x2`). A function with no table, and a fused product,
are refused by name with the conversion to write. The FNUZ floats `f8e4m3fnuz` and `f8e5m2fnuz` compute the same
way and are held to mpmath alone: they have no negative zero and one NaN. A function with no table for them, or
for the block scale, computes through float32 by the conversion composed in software. A fused
product of a type of 6 bits or fewer is a table of every triple, `clip` and the `replace_*` functions select by
the tables of the comparisons, and the block scale `e8m0` multiplies, divides, adds and subtracts as the power of
two it is.

The complex values of 2 narrow parts compute too. `c8` is one byte, and its operators are tables of every pair of
bytes: each part of a result is the exact fraction placed on the grid of an `f4e2m1`. `c16` is 2 bytes, too many
codes for a table of pairs, so its operators are written on its parts and each operation of a part rounds once; a
function of one `c16` value is 2 tables of its 2 codes, the exact result with each part placed on its grid."""

import ml_dtypes
import numpy as np
import pytest
from scipy import special

import krn
from krn.errors import PerformanceWarning, TargetError

from ..helpers.narrow_complex import (
    byte_pairs,
    computed_bytes,
    computed_pairs,
    drawn_pairs,
    every_byte,
    exact_byte,
    parted,
    root_codes,
)
from ..helpers.narrow_grid import Grid, differing, scale_pairs, scale_wants, scaled
from ..kernels import tabled_callers as callers


@pytest.mark.parametrize("label", Grid.CONVERTED)
def test_an_operator_of_narrow_floats_equals_the_float32_route_for_every_pair_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.pairs()
    for device in krn.devices():
        out, by_float32, _ = grid.operated(device, first, second)
        for row, name in enumerate(Grid.OPERATORS):
            other = differing(out[row], by_float32[row].view(np.uint8))
            assert not other, (device.target.arch, label, name, len(other), other[:3])


@pytest.mark.parametrize("label", list(Grid.DTYPES))
def test_an_operator_of_narrow_floats_is_the_exact_result_placed_on_the_grid_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.pairs()
    sample = np.random.default_rng(11).choice(first.size, min(first.size, 4096), replace=False)
    wants = grid.expected(Grid.OPERATORS, first[sample], second[sample])
    for device in krn.devices():
        out = grid.operated(device, first, second)[0]
        for row, name in enumerate(Grid.OPERATORS):
            wrong = differing(out[row][sample], wants[name])
            assert not wrong, (device.target.arch, label, name, len(wrong), sample[wrong[:3]].tolist())


@pytest.mark.parametrize("label", list(Grid.DTYPES))
def test_a_comparison_of_narrow_floats_orders_every_pair_as_their_values_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.pairs()
    wants = grid.compared(first, second)
    for device in krn.devices():
        order = grid.operated(device, first, second)[2]
        for row, name in enumerate(Grid.ORDERS):
            assert np.array_equal(order[row], wants[row]), (device.target.arch, label, name)


@pytest.mark.parametrize("label", list(Grid.DTYPES))
def test_a_function_of_a_narrow_float_is_its_exact_value_rounded_to_the_type_for_every_code(label: str) -> None:
    grid = Grid(label)
    codes = grid.codes()
    wants = grid.expected((*Grid.UNARY, "negative"), codes)
    for device in krn.devices():
        out, negated = grid.functioned(device, codes)
        for row, name in enumerate(Grid.UNARY):
            wrong = differing(out[row], wants[name])
            assert not wrong, (device.target.arch, label, name, len(wrong), wrong[:4])
        assert not differing(negated, wants["negative"]), (device.target.arch, label, "negation")


@pytest.mark.parametrize("label", list(Grid.DTYPES))
def test_a_function_of_2_narrow_floats_is_its_exact_value_rounded_to_the_type(label: str) -> None:
    grid = Grid(label)
    chosen = np.random.default_rng(13).choice(4**grid.bits, min(4**grid.bits, 4096), replace=False)
    first, second = (operand[chosen] for operand in grid.pairs())
    wants = grid.expected(Grid.BINARY, first, second)
    for device in krn.devices():
        out = np.zeros((len(Grid.BINARY), first.size), grid.dtype)
        callers.pairs[device](first, second, out)
        for row, name in enumerate(Grid.BINARY):
            wrong = differing(out[row], wants[name])
            assert not wrong, (device.target.arch, label, name, len(wrong), wrong[:4])


@pytest.mark.parametrize("label", list(Grid.DTYPES))
def test_a_tile_of_narrow_floats_computes_each_element_as_a_scalar_does_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.drawn(17, (2, 8, 64))
    for device in krn.devices():
        total, root, less = np.zeros_like(first), np.zeros_like(first), np.zeros(first.shape, np.bool_)
        callers.tiled[device](first, second, total, root, less)
        out, _, order = grid.operated(device, first.ravel(), second.ravel())
        roots = grid.functioned(device, first.ravel())[0]
        assert not differing(total.ravel(), out[0].view(np.uint8)), (device.target.arch, label, "sum")
        assert not differing(root.ravel(), roots[0].view(np.uint8)), (device.target.arch, label, "sqrt")
        assert np.array_equal(less.ravel(), order[0]), (device.target.arch, label, "order")


def test_an_element_of_a_vector_packed_2_codes_to_a_byte_computes_as_an_f4e2m1_on_every_device() -> None:
    grid = Grid("f4e2m1")
    first, second = grid.pairs()
    for device in krn.devices():
        total, root = np.zeros_like(first), np.zeros_like(first)
        callers.unpacked[device](first, second, total, root)
        out = grid.operated(device, first, second)[0]
        roots = grid.functioned(device, first)[0]
        assert not differing(total, out[0].view(np.uint8)), (device.target.arch, "packed sum")
        assert not differing(root, roots[0].view(np.uint8)), (device.target.arch, "packed sqrt")


def test_a_function_with_no_table_computes_through_float32_and_warns_on_every_device() -> None:
    codes = np.ones(4, ml_dtypes.float8_e4m3fn)
    for device in krn.devices():
        # j0(1) is 0.7652, which is 0.75 on a grid that steps by 0.0625 there, and 1 * 1 + 1 is 2
        for probe, want in ((callers.unlisted, 0.75), (callers.fused, 2.0)):
            out = np.zeros_like(codes)
            with pytest.warns(PerformanceWarning, match="f8e4m3fn is emulated"):
                probe[device](codes, out)
            assert out.astype(np.float64).tolist() == [want] * 4, (device.target.arch, want, out)


@pytest.mark.parametrize(
    "kind",
    (ml_dtypes.float8_e4m3fnuz, ml_dtypes.float8_e5m2fnuz, ml_dtypes.float8_e8m0fnu),
    ids=lambda kind: kind.__name__,
)
def test_a_function_with_no_table_of_an_fnuz_float_or_a_block_scale_computes_through_float32(
    kind: type[np.generic],
) -> None:
    """The Bessel function j0 of every code against SciPy's value, placed in the type by ml_dtypes."""
    codes = np.arange(256, dtype=np.uint8).view(kind)
    with np.errstate(all="ignore"):
        want = special.j0(codes.astype(np.float64)).astype(np.float32).astype(kind)
    for device in krn.devices():
        out = np.zeros_like(codes)
        with pytest.warns(PerformanceWarning, match="is emulated"):
            callers.unlisted_of_any[device](codes, out)
        assert np.array_equal(out.view(np.uint8), want.view(np.uint8)), device.target.arch


@pytest.mark.parametrize("label", ["f4e2m1", "f6e2m3", "f6e3m2"])
def test_a_fused_product_of_narrow_floats_of_6_bits_or_fewer_rounds_the_exact_value_once(label: str) -> None:
    grid = Grid(label)
    first, second, third = grid.drawn(31, (3, 4096))
    wants = grid.expected(("fma",), first, second, third)["fma"]
    for device in krn.devices():
        out = np.zeros_like(first)
        callers.fused3[device](first, second, third, out)
        wrong = differing(out, wants)
        assert not wrong, (device.target.arch, label, len(wrong), wrong[:4])


@pytest.mark.parametrize("label", list(Grid.DTYPES))
def test_clip_and_replace_of_narrow_floats_select_by_the_order_of_their_values_on_every_device(label: str) -> None:
    grid = Grid(label)
    codes = grid.drawn(37, (3, 4096)).view(np.uint8)
    value, low, high = grid.values[codes]
    with np.errstate(all="ignore"):
        limited = np.where(value < low, codes[1], np.where(value > high, codes[2], codes[0]))
        replaced = np.where(value < low, codes[2], codes[0])
    for device in krn.devices():
        out = np.zeros((2, 4096), grid.dtype)
        callers.limited[device](*codes.view(grid.dtype), out)
        assert np.array_equal(out.view(np.uint8), np.stack([limited, replaced])), (device.target.arch, label)


def test_2_block_scales_multiply_divide_add_and_subtract_as_powers_of_two_on_every_device() -> None:
    first, second = scale_pairs()
    wants = scale_wants(first, second)
    for device in krn.devices():
        outs = scaled(device, first, second)
        for name, want in wants.items():
            wrong = np.flatnonzero(outs[name] != want)
            assert wrong.size == 0, (device.target.arch, name, wrong.size, wrong[:4].tolist())


@pytest.mark.parametrize("operation", Grid.OPERATORS)
def test_a_c8_operator_is_the_exact_result_with_each_part_placed_on_its_grid_on_every_device(operation: str) -> None:
    grid = Grid("f4e2m1")
    first, second = byte_pairs()
    kept = np.flatnonzero((second["nibbles"] & 0x77) != 0) if operation == "div" else np.arange(65536)
    lefts, rights = first["nibbles"][kept].tolist(), second["nibbles"][kept].tolist()
    for device in krn.devices():
        got = computed_bytes(device, first, second)[0][Grid.OPERATORS.index(operation)][kept]
        wants = [exact_byte(grid, operation, *row) for row in zip(lefts, rights, got.tolist(), strict=True)]
        wrong = differing(got, wants)
        assert not wrong, (device.target.arch, operation, len(wrong), [(lefts[i], rights[i]) for i in wrong[:3]])


def test_the_sign_functions_the_size_and_the_equality_of_a_c8_follow_its_2_codes_on_every_device() -> None:
    grid = Grid("f4e2m1")
    first, second = (operand["nibbles"] for operand in byte_pairs())
    # a zero of either sign is one value, so 2 bytes that differ in the sign of a zero part are equal
    equal = (grid.values[first & 15] == grid.values[second & 15]) & (
        grid.values[first >> 4] == grid.values[second >> 4]
    )
    sizes = grid.expected(("hypot",), (first & 15).view(grid.dtype), (first >> 4).view(grid.dtype))["hypot"]
    for device in krn.devices():
        _, turned, size, same = computed_bytes(device, *byte_pairs())
        assert np.array_equal(turned, np.stack([first ^ 0x88, first ^ 0x80])), (device.target.arch, "signs")
        assert not differing(size, sizes), (device.target.arch, "abs")
        assert np.array_equal(same, equal), (device.target.arch, "equality")


def test_a_function_of_a_c8_is_its_table_or_computes_in_c64_or_is_refused_by_name_on_every_device() -> None:
    held = every_byte()
    roots = root_codes(Grid("f4e2m1"), (held["nibbles"] & 15).tolist(), (held["nibbles"] >> 4).tolist())
    for device in krn.devices():
        out = np.zeros_like(held)
        callers.root_in_a_byte[device](held, out)
        assert out["nibbles"].tolist() == [low | high << 4 for low, high in roots], device.target.arch
        out, twin = np.zeros_like(held), np.zeros_like(held)
        with pytest.warns(PerformanceWarning, match="c8 is emulated"):
            callers.unlisted_in_a_byte[device](held, out, twin)
        assert out["nibbles"].tolist() == twin["nibbles"].tolist(), device.target.arch
        with pytest.raises(TargetError, match="erf has no table for c8"):
            callers.formless_in_a_byte[device](held, np.zeros_like(held))


@pytest.mark.parametrize("operation", Grid.OPERATORS)
def test_a_c16_operator_rounds_each_operation_of_a_part_once_on_every_device(operation: str) -> None:
    grid = Grid("f8e4m3fn")
    first, second = drawn_pairs(19, 1500)
    lefts, rights = (operand.view(np.uint8).reshape(-1, 2).tolist() for operand in (first, second))
    wants = [list(parted(grid, operation, (a[0], a[1]), (b[0], b[1]))) for a, b in zip(lefts, rights, strict=True)]
    for device in krn.devices():
        got = computed_pairs(device, first, second)[0][Grid.OPERATORS.index(operation)]
        wrong = [i for i, pair in enumerate(got.view(np.uint8).reshape(-1, 2).tolist()) if pair != wants[i]]
        assert not wrong, (device.target.arch, operation, len(wrong), [(lefts[i], rights[i]) for i in wrong[:3]])


def test_the_sign_functions_the_size_and_the_equality_of_a_c16_follow_its_2_codes_on_every_device() -> None:
    grid = Grid("f8e4m3fn")
    first = drawn_pairs(23, 2000)[0]
    codes = first.view(np.uint8).reshape(-1, 2)
    sizes = grid.expected(("hypot",), first["real"], first["imag"])["hypot"]
    for device in krn.devices():
        _, turned, size, same = computed_pairs(device, first, first)
        signs = np.stack([codes ^ np.uint8(0x80), codes ^ np.array([0, 0x80], np.uint8)])
        assert np.array_equal(turned.view(np.uint8).reshape(2, -1, 2), signs), (device.target.arch, "signs")
        assert not differing(size, sizes), (device.target.arch, "abs")
        # a value equals itself unless a part is a NaN
        assert np.array_equal(same, ~np.isnan(grid.values[codes]).any(axis=1)), (device.target.arch, "equality")


def test_a_function_of_a_conjugate_is_the_conjugate_of_the_function_for_c8_and_c16_on_every_device() -> None:
    """exp(x - 0j) is e**x - 0j: a zero part keeps the sign C99 gives it, which NumPy's exponential and sine lose."""
    pairs = drawn_pairs(31, 4096)[0].view(np.uint8).reshape(-1, 2)
    pairs[:512, 0], pairs[:512, 1] = np.tile(np.arange(256, dtype=np.uint8), 2), np.repeat([0x00, 0x80], 256)
    for values in (every_byte().view(np.uint8).reshape(-1, 1), pairs):
        mirror = values.copy()
        mirror[:, -1] ^= 0x80  # the sign of the imaginary part is the top bit of the last byte of either type
        for device in krn.devices():
            out, twin = (np.zeros((5, len(values), values.shape[1]), np.uint8) for _ in range(2))
            dtype = every_byte().dtype if values.shape[1] == 1 else drawn_pairs(31, 1)[0].dtype
            callers.five_of_a_complex[device](values.copy().view(dtype).ravel(), out.view(dtype)[..., 0])
            callers.five_of_a_complex[device](mirror.view(dtype).ravel(), twin.view(dtype)[..., 0])
            twin[..., -1] ^= 0x80
            # an `f8e4m3fn` NaN has 2 codes, and which one a function gives is not part of the symmetry
            settled = ~((out & 0x7F) == 0x7F).any(axis=2) if values.shape[1] == 2 else np.ones(out.shape[:2], np.bool_)
            wrong = np.argwhere((out != twin).any(axis=2) & settled)
            assert not len(wrong), (device.target.arch, values.shape[1], len(wrong), wrong[:4].tolist())


def test_a_function_of_a_c16_is_2_tables_or_computes_in_c64_or_is_refused_by_name_on_every_device() -> None:
    held = drawn_pairs(29, 4096)[0]
    codes = held.view(np.uint8).reshape(-1, 2)
    roots = root_codes(Grid("f8e4m3fn"), codes[:, 0].tolist(), codes[:, 1].tolist())
    for device in krn.devices():
        out = np.zeros_like(held)
        callers.root_in_2_bytes[device](held, out)
        assert out.view(np.uint8).reshape(-1, 2).tolist() == [list(pair) for pair in roots], device.target.arch
        out, twin = np.zeros_like(held), np.zeros_like(held)
        with pytest.warns(PerformanceWarning, match="c16 is emulated"):
            callers.unlisted_in_2_bytes[device](held, out, twin)
        assert np.array_equal(out.view(np.uint8), twin.view(np.uint8)), device.target.arch
        with pytest.raises(TargetError, match="erf has no table for c16"):
            callers.formless_in_2_bytes[device](held, np.zeros_like(held))
