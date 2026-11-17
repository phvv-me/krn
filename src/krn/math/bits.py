"""Bit reinterpretation: `bitcast(x, dtype)` reads the bits of a value as another type of the same width, and
`x.view(dtype)` is the same on every element of a tensor or tile. No value is converted: a float32 gives its bit
pattern as a uint32, a uint16 read as float16 is that half-precision value, and a NaN keeps its payload.

The types are float16, bfloat16, float32 and float64, and the signed and unsigned integers. Each argument must be a
typed value, not a Python number, since a Python number has no width. A width mismatch is refused by name, and the
remedy is `.to(dtype)`, which converts the value and so changes it; `bitcast` never does. The printers emit LLVM's
`bitcast` on NVIDIA, the CPU and Metal; cuTile and CuTe refuse the node by name until they print it.

    bits = bitcast(x, u32)        # x: a float32 scalar, tile or tensor element
    view = matrix.view(u16)       # the same on a matrix of float16 or bfloat16 elements
"""

from typing import overload

from krn._internals.operation import operation
from krn.frontend.declarations import intercepted_by_capture
from krn.frontend.tensor import Tensor
from krn.frontend.tile import Rank, Tile
from krn.types import f32, f64, i32, i64, u32
from krn.types.numbers.scalar import Scalar


@overload
def bitcast[U: Scalar](x: Scalar | int | float, dtype: type[U]) -> U: ...


@overload
def bitcast[U: Scalar, E: Scalar, D: Rank](x: Tile[E, D], dtype: type[U]) -> Tile[U, D]: ...


@overload
def bitcast[U: Scalar, E: Scalar, D: Rank](x: Tensor[E, D], dtype: type[U]) -> Tensor[U, D]: ...


def bitcast[U: Scalar, E: Scalar](x: E | int | float | Tile[E] | Tensor[E], dtype: type[U]) -> U | Tile[U] | Tensor[U]:
    """The bits of `x` read as `dtype`, of the same width; the value is not converted (see the module docstring)."""
    intercepted_by_capture("math.bitcast")


@operation
def float_as_int(x: f32) -> i32:
    """The bits of a float32 read as a signed 32-bit integer, as CUDA's __float_as_int: `bitcast(x, i32)`."""
    return bitcast(x, i32)


@operation
def float_as_uint(x: f32) -> u32:
    """The bits of a float32 read as an unsigned 32-bit integer, as CUDA's __float_as_uint: `bitcast(x, u32)`."""
    return bitcast(x, u32)


@operation
def int_as_float(x: i32) -> f32:
    """The bits of a signed 32-bit integer read as a float32, as CUDA's __int_as_float: `bitcast(x, f32)`."""
    return bitcast(x, f32)


@operation
def uint_as_float(x: u32) -> f32:
    """The bits of an unsigned 32-bit integer read as a float32, as CUDA's __uint_as_float: `bitcast(x, f32)`."""
    return bitcast(x, f32)


@operation
def double_as_longlong(x: f64) -> i64:
    """The bits of a float64 read as a signed 64-bit integer, as CUDA's __double_as_longlong: `bitcast(x, i64)`."""
    return bitcast(x, i64)


@operation
def longlong_as_double(x: i64) -> f64:
    """The bits of a signed 64-bit integer read as a float64, as CUDA's __longlong_as_double: `bitcast(x, f64)`."""
    return bitcast(x, f64)
