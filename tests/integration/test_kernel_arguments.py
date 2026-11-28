"""A kernel passed as an argument is a function the kernel expands: a device function binds by name, a partial binds its
numbers as constants and its tensors as runtime operands, two functions are two specializations, and the forms krn does
not admit are refused by name on every device `krn.devices()` lists."""

import functools
from dataclasses import dataclass

import numpy as np
import pytest

import krn
from krn import Const, Kernel, T, Vector, empty_like, items, kernel
from krn.errors import CaptureError


@dataclass
class Holder:
    pass


@kernel
def square(v: T.f32) -> T.f32:
    return v * v


@kernel
def scale(v: T.f32, factor):
    return v * factor


@kernel
def multiply(v, factor):
    return v * factor


@kernel
def add_at(v: T.f32, table, k: Const[int]) -> T.f32:
    return v + table[k]


@kernel
def map_values(x: Vector[T.f32], fn: Kernel[[T.f32], T.f32]) -> Vector[T.f32]:
    y = empty_like(x)
    for i in items(x.shape[0]):
        y[i] = fn(x[i])
    return y


def nested():
    @kernel
    def inner(v: T.f32) -> T.f32:
        return v

    return inner


X = np.array([2, 3, 5], np.float32)


def test_a_device_function_argument_is_expanded_by_name_on_every_device() -> None:
    for device in krn.devices():
        out = map_values(krn.tensor(X, device=device), fn=square).numpy()
        np.testing.assert_array_equal(out, X * X)


def test_a_partial_binds_a_scalar_as_a_constant_and_a_tensor_as_an_operand() -> None:
    table = np.array([10, 20, 30], np.float32)
    for device in krn.devices():
        bound = functools.partial(add_at, table=krn.tensor(table, device=device), k=1)
        np.testing.assert_array_equal(map_values(krn.tensor(X, device=device), fn=bound).numpy(), X + table[1])
        bound_scale = functools.partial(scale, factor=T.f32(4.0))
        np.testing.assert_array_equal(map_values(krn.tensor(X, device=device), fn=bound_scale).numpy(), 4 * X)


def test_two_functions_and_two_constants_are_two_specializations() -> None:
    table = np.array([1, 2, 3], np.float32)
    for device in krn.devices():
        x = krn.tensor(X, device=device)
        np.testing.assert_array_equal(map_values(x, fn=functools.partial(scale, factor=2.0)).numpy(), 2 * X)
        np.testing.assert_array_equal(map_values(x, fn=functools.partial(scale, factor=5.0)).numpy(), 5 * X)
        np.testing.assert_array_equal(map_values(x, fn=square).numpy(), X * X)
        np.testing.assert_array_equal(map_values(x, fn=functools.partial(add_at, table=table, k=0)).numpy(), X + 1)


def test_changed_tensor_contents_reach_the_launch_without_a_new_specialization() -> None:
    table = np.array([10, 20, 30], np.float32)
    bound = functools.partial(add_at, table=table, k=2)
    np.testing.assert_array_equal(map_values(X, fn=bound).numpy(), X + 30)
    table[2] = 7
    np.testing.assert_array_equal(map_values(X, fn=bound).numpy(), X + 7)


def test_a_placeholder_takes_the_call_argument_in_its_slot() -> None:
    for device in krn.devices():
        bound = functools.partial(multiply, functools.Placeholder, 3.0)
        np.testing.assert_array_equal(map_values(krn.tensor(X, device=device), fn=bound).numpy(), 3 * X)


def test_a_partialmethod_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match=r"functools\.partialmethod"):
        map_values(X, fn=functools.partialmethod(scale, factor=2.0))


def test_a_partial_over_a_function_that_is_not_a_kernel_is_refused() -> None:
    with pytest.raises(TypeError, match="not a kernel"):
        map_values(X, fn=functools.partial(len, [1, 2]))


def test_a_kernel_defined_inside_a_function_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match="defined inside a function"):
        map_values(X, fn=nested())


def test_a_bound_method_of_a_struct_kernel_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match="bound method of a struct kernel"):
        map_values(X, fn=add_at.__get__(Holder()))


@kernel
def unannotated(x: Vector[T.f32], fn) -> Vector[T.f32]:
    y = empty_like(x)
    for i in items(x.shape[0]):
        y[i] = fn(x[i])
    return y


@kernel
def vector_typed(x: Vector[T.f32], fn: Vector[T.f32]) -> Vector[T.f32]:
    y = empty_like(x)
    for i in items(x.shape[0]):
        y[i] = x[i]
    return y


def test_a_kernel_argument_needs_no_annotation_and_one_that_names_another_type_is_refused() -> None:
    for device in krn.devices():
        np.testing.assert_array_equal(unannotated(krn.tensor(X, device=device), fn=square).numpy(), X * X)
    with pytest.raises(CaptureError, match="receives a kernel, so its annotation names one"):
        vector_typed(X, fn=square)
