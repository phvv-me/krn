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

from ...frontend.declarations import intercepted_by_capture
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types.numbers.scalar import Scalar


@overload
def bitcast[U: Scalar](x: Scalar | int | float, dtype: type[U]) -> U: ...


@overload
def bitcast[U: Scalar, E: Scalar, D: Rank](x: Tile[E, D], dtype: type[U]) -> Tile[U, D]: ...


@overload
def bitcast[U: Scalar, E: Scalar, D: Rank](x: Tensor[E, D], dtype: type[U]) -> Tensor[U, D]: ...


def bitcast[U: Scalar, E: Scalar](x: E | int | float | Tile[E] | Tensor[E], dtype: type[U]) -> U | Tile[U] | Tensor[U]:
    """The bits of `x` read as `dtype`, of the same width; the value is not converted (see the module docstring)."""
    intercepted_by_capture("math.bitcast")
