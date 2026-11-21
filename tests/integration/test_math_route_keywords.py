"""A call of an elementary function names its route by keyword, read when the kernel is captured.

`approx=True` is the approximate form of the target, what `krn.fast.math` names, and `via=T.f32` computes in that
float type and converts the result back to the type of the operand. Each is held on every device `krn.devices()`
lists against the same computation written out, bit for bit. A fraction is no type a float converts back to, so
`via=T.f64` of one places the f64 value on a power-of-two denominator: 30 bits of a `q64`, where the default route
places the f32 value of the f32 quotient. A complex operand takes a complex type, `via=T.c128`. A device with no f64
refuses either keyword by name.

A function with versions takes one keyword in their place: `math.tanh(x, method="precise")` is its most exact
version on the device and `method="approx"`, which a call that names none takes, its fastest. Each version of an
f32 `tanh` is held within the bound the function states for the device (`math.tanh.bound`). `method="native"` is
the device's own function, and a version a type has no path for is not implemented: a native tanh of an integer,
an approximate one of a complex value. A tile has the bits of its elements in either version.
The method forms take the same argument: `x.tanh(method="precise")` of a tile, in place and of a tensor on the host
give the bits of the function form."""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, fast, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature

Q64 = np.dtype([("num", np.int32), ("den", np.uint32)])


@kernel
def approximate(x: Vector[T.f32], out: Vector[T.f32], twin: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i], approx=True) + math.asinh(x[i], approx=False)
        twin[i] = fast.math.exp10(x[i]) + math.asinh(x[i])


@kernel
def through(x: Vector[T.f16], out: Vector[T.f16], twin: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i], via=T.f32) + math.sqrt(x[i], via=T.f32)
        wide = x[i].to(T.f32)
        twin[i] = math.exp10(wide).to(T.f16) + math.sqrt(wide).to(T.f16)


@kernel
def fractions(x: Vector[T.q64], out: Matrix[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = math.asinh(x[i], via=T.f64)
        out[1, i] = math.sinpi(x[i], via=T.f64)


@kernel
def turned(z: Vector[T.c64], out: Vector[T.c64], twin: Vector[T.c64]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.square(z[i], via=T.c128) + math.sqrt(z[i], via=T.c128)
        wide = z[i].to(T.c128)
        twin[i] = math.square(wide).to(T.c64) + math.sqrt(wide).to(T.c64)


@kernel
def versions(x: Vector[T.f32], out: Matrix[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = math.tanh(x[i], method="approx")
        out[1, i] = math.tanh(x[i], method="precise")
        out[2, i] = math.tanh(x[i])


@kernel
def natives(x: Vector[T.f32], out: Matrix[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = math.tanh(x[i], method="native")
        out[1, i] = math.exp(x[i], method="native")


@kernel
def native_whole(x: Vector[T.u8], out: Vector[T.u8]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i], method="native")


@kernel
def approximate_complex(x: Vector[T.c64], out: Vector[T.c64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i], method="approx")


def test_method_picks_a_version_of_tanh_and_a_call_that_names_none_takes_the_approximate_one_on_every_device() -> None:
    x = np.concatenate([np.linspace(-9.5, 9.5, 4096), np.geomspace(1e-6, 1.0, 1024)]).astype(np.float32)
    want = np.tanh(x.astype(np.float64))
    unit = np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    for device in krn.devices():
        out = np.zeros((3, x.size), np.float32)
        versions[device](x, out)
        off = (np.abs(out[:2] - want) / unit).max(axis=1)
        stated = [math.tanh.bound(device.target, T.f32, method) for method in ("approx", "precise")]
        assert all(bound and found <= bound for found, bound in zip(off, stated, strict=True)), (off, stated)
        assert np.abs(out).max() <= 1.0, device.target.arch
        np.testing.assert_array_equal(out[2], out[0], err_msg=device.target.arch)


def test_native_is_the_function_of_the_device_within_4_units_of_an_f32_on_every_device() -> None:
    x = np.linspace(-4.0, 4.0, 512).astype(np.float32)
    want = np.stack([np.tanh(x.astype(np.float64)), np.exp(x.astype(np.float64))])
    unit = np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    for device in krn.devices():
        out = np.zeros((2, x.size), np.float32)
        natives[device](x, out)
        assert (np.abs(out - want) / unit).max() <= 4.0, device.target.arch


def test_a_version_a_type_has_no_path_for_is_not_implemented_and_names_what_it_has_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(NotImplementedError, match=r"no `native` version of u8.*it has `precise`"):
            native_whole[device](np.arange(4, dtype=np.uint8), np.zeros(4, np.uint8))
        with pytest.raises(NotImplementedError, match="no `approx` version of c64"):
            approximate_complex[device](np.ones(4, np.complex64), np.zeros(4, np.complex64))


@kernel
def forms(x: Matrix[T.f32], function: Matrix[T.f32], method: Matrix[T.f32], held: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 16)
    function[rows, cols] = math.tanh(x[rows, cols], method="precise")
    method[rows, cols] = x[rows, cols].tanh(method="precise")
    held[rows, cols].tanh_(method="precise")


@kernel
def by_element[X: T.ℂ](x: Matrix[X], fast: Matrix[X], exact: Matrix[X]) -> None:
    for i, j in items(x):
        fast[i, j] = math.tanh(x[i, j])
        exact[i, j] = math.tanh(x[i, j], method="precise")


@kernel
def by_tile[X: T.ℂ](x: Matrix[X], fast: Matrix[X], exact: Matrix[X]) -> None:
    rows, cols = block.tile(8, 8)
    fast[rows, cols] = math.tanh(x[rows, cols])
    exact[rows, cols] = math.tanh(x[rows, cols], method="precise")


def test_a_tile_of_tanh_has_the_bits_of_its_elements_in_either_version_on_every_device() -> None:
    real = np.linspace(-9.0, 9.0, 64).reshape(8, 8)
    for device in krn.devices():
        for x in (real.astype(np.float32), real.astype(np.float16), (real + 0.5j * real.T).astype(np.complex64)):
            each, tiled = np.zeros((2, 8, 8), x.dtype), np.zeros((2, 8, 8), x.dtype)
            by_element[device](x, each[0], each[1])
            by_tile[device](x, tiled[0], tiled[1])
            np.testing.assert_array_equal(tiled, each, err_msg=f"{device.target.arch} {x.dtype}")


def test_the_method_forms_of_tanh_take_the_method_of_the_function_on_every_device() -> None:
    x = np.linspace(-6.0, 6.0, 64, dtype=np.float32).reshape(4, 16)
    for device in krn.devices():
        function, method, held = np.zeros_like(x), np.zeros_like(x), x.copy()
        forms[device](x, function, method, held)
        on_host = krn.tensor(x, device=device).tanh(method="precise").numpy()
        for name, got in (("tile", method), ("in place", held), ("host", on_host)):
            np.testing.assert_array_equal(got, function, err_msg=f"{device.target.arch} {name}")


def test_approx_is_the_approximate_form_of_the_target_on_every_device() -> None:
    x = np.linspace(0.25, 4.0, 256).astype(np.float32)
    for device in krn.devices():
        out, twin = np.zeros_like(x), np.zeros_like(x)
        approximate[device](x, out, twin)
        np.testing.assert_array_equal(out, twin, err_msg=device.target.arch)


def test_via_computes_in_the_named_float_and_converts_back_on_every_device() -> None:
    x = np.linspace(0.25, 4.0, 256).astype(np.float16)
    for device in krn.devices():
        out, twin = np.zeros_like(x), np.zeros_like(x)
        through[device](x, out, twin)
        np.testing.assert_array_equal(out, twin, err_msg=device.target.arch)


def test_via_of_a_fraction_is_the_correctly_rounded_value_and_fails_where_the_device_lacks_the_type() -> None:
    x = np.array([(22, 7), (1, 3), (99, 98), (5, 2)], Q64)
    quotient = x["num"].astype(np.float64) / x["den"].astype(np.float64)
    want = np.stack([np.arcsinh(quotient), np.sin(np.pi * quotient)])
    for device in krn.devices():
        out = np.zeros((2, 4), Q64)
        if not device.target.has(Feature.FLOAT64):
            with pytest.raises(TargetError, match="f64 is not available"):
                fractions[device](x, out)
            continue
        fractions[device](x, out)
        got = out["num"].astype(np.float64) / out["den"].astype(np.float64)
        assert np.abs(got - want).max() <= 2.0**-29, (device.target.arch, got - want)


def test_via_of_a_complex_operand_computes_in_the_complex_type_and_fails_where_the_device_lacks_it() -> None:
    z = (np.linspace(0.25, 3.0, 64) + 1j * np.linspace(2.5, 0.25, 64)).astype(np.complex64)
    for device in krn.devices():
        out, twin = np.zeros_like(z), np.zeros_like(z)
        if not device.target.has(Feature.FLOAT64):
            with pytest.raises(TargetError, match=r"(c128|f64) is not available"):
                turned[device](z, out, twin)
            continue
        turned[device](z, out, twin)
        np.testing.assert_array_equal(out, twin, err_msg=device.target.arch)
