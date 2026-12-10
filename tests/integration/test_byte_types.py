import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, math
from krn import types as T

from ..helpers.byte_types import FLOATS, WHOLE, codes, grid, held_integers, held_sums, nearest, results, steps, wrapped


@kernel
def stepped[I: T.Z](x: Vector[I], out: Vector[I]) -> None:
    for i in items(x):
        out[i] = x[i] + x[i] - x[i] * x[i]


@kernel
def exp_each[X: T.R](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x):
        out[i] = math.exp(x[i])


@kernel
def log_each[X: T.R](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x):
        out[i] = math.log(x[i])


@kernel
def sqrt_each[X: T.R](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x):
        out[i] = math.sqrt(x[i])


@kernel
def sin_each[X: T.R](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x):
        out[i] = math.sin(x[i])


@kernel
def tanh_each[X: T.R](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x):
        out[i] = math.tanh(x[i])


@kernel
def asinh_in_single[X: T.R](x: Vector[X], out: Vector[X]) -> None:
    for i in items(x):
        out[i] = math.asinh(x[i], via=T.f32)


@kernel
def widened[X: T.R](x: Vector[X], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i].to(T.f32)


@kernel
def summed[X: T.R](x: Vector[X], y: Vector[X], out: Vector[X], negated: Vector[X], flag: Vector[T.u1]) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]
        negated[i] = -x[i]
        flag[i] = x[i] < y[i]


EACH = {"exp": exp_each, "log": log_each, "sqrt": sqrt_each, "sin": sin_each, "tanh": tanh_each}


@pytest.mark.parametrize("label", WHOLE)
def test_an_integer_below_a_byte_is_stored_as_its_value_and_wraps_in_its_width_on_every_device(label: str) -> None:
    x = held_integers(label)
    plain = x.view(x.dtype[0]).astype(np.int64)
    want = wrapped(plain + plain - plain * plain, label)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            stepped(x, out)
            assert out.view(x.dtype[0]).tolist() == want.tolist(), (device.target.arch, label)


@pytest.mark.parametrize("label", WHOLE)
def test_a_function_of_an_integer_below_a_byte_is_the_exact_value_rounded_to_its_type_on_every_device(
    label: str,
) -> None:
    x = held_integers(label)
    for name, route in EACH.items():
        exact = [nearest(name, int(value), label) for value in x.view(x.dtype[0])]
        kept = np.array([found is not None for found in exact])
        if not kept.any():
            continue
        for device in krn.devices():
            with device:
                out = np.zeros(int(kept.sum()), x.dtype)
                route(x[kept], out)
                assert out.view(x.dtype[0]).tolist() == [found for found in exact if found is not None], (label, name)


@pytest.mark.parametrize("label", FLOATS)
def test_every_code_of_a_float_below_a_byte_converts_to_its_value_on_every_device(label: str) -> None:
    for device in krn.devices():
        with device:
            out = np.zeros(grid(label).size, np.float32)
            widened(codes(label), out)
            assert np.array_equal(out, grid(label).astype(np.float32)), (device.target.arch, label)


@pytest.mark.parametrize("label", FLOATS)
def test_a_function_of_a_float_below_a_byte_is_within_a_step_of_its_value_on_every_device(label: str) -> None:
    values, x = grid(label), codes(label)
    for name, route in (*EACH.items(), ("asinh in f32", asinh_in_single)):
        exact = results(name.split()[0], values)
        kept = np.isfinite(exact)
        bound = 0.5 if name == "asinh in f32" else 1.0
        for device in krn.devices():
            with device:
                out = np.zeros(int(kept.sum()), x.dtype)
                route(x[kept], out)
                off = steps(values[out.view(np.uint8)], exact[kept], values)
                assert off <= bound * (1 + 1e-9), (device.target.arch, label, name, off)


@pytest.mark.parametrize("label", FLOATS)
def test_the_operators_of_a_float_below_a_byte_are_exact_where_the_type_holds_the_result_on_every_device(
    label: str,
) -> None:
    values = grid(label)
    left, right = held_sums(values)
    x, y = codes(label)[left], codes(label)[right]
    for device in krn.devices():
        with device:
            out, negated, flag = np.zeros_like(x), np.zeros_like(x), np.zeros(x.size, np.bool_)
            summed(x, y, out, negated, flag)
            assert np.array_equal(values[out.view(np.uint8)], values[left] + values[right]), (device.target.arch, label)
            assert np.array_equal(values[negated.view(np.uint8)], -values[left]), (device.target.arch, label)
            assert flag.tolist() == (values[left] < values[right]).tolist(), (device.target.arch, label)
