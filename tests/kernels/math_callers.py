"""Kernels that call `krn.math` functions through the package attribute and through a from-import, which must capture to
one IR, and a kernel that calls `cbrt`, which Apple refuses by name."""

import krn
from krn import Vector, kernel
from krn import types as T
from krn.math import exp


@kernel
def entry_attribute(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = krn.math.exp(x[0])


@kernel
def entry_import(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = exp(x[0])


@kernel
def entry_cbrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = krn.math.cbrt(x[0])


@kernel
def entry_exp_half(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    out[0] = krn.math.exp(x[0])


@kernel
def entry_ldexp_float_exponent(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = krn.math.ldexp(x[0], 2.5)


@kernel
def entry_pow_integer_base(n: Vector[T.i32], out: Vector[T.f32]) -> None:
    out[0] = krn.math.pow(n[0], 2.0)
