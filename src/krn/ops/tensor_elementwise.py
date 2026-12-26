"""The comparisons of a device tensor with a number, which make the mask a `cumsum` reads."""

from collections.abc import Callable
from math import prod
from typing import Final

from .. import Kernel, Tensor, Vector, items, kernel
from .. import types as T
from ..compiler.dtypes import from_sketch
from .held import held
from .tensor_reduce import flat


@kernel
def compare_scalar[E: T.Scalar](x: Vector[E], s: T.f32, out: Vector[T.u1], fn: Kernel[[T.f32, T.f32], T.u1]) -> None:
    for i in items(out):
        out[i] = fn(T.f32(x[i]), s)


@kernel
def _lt(a: T.f32, b: T.f32) -> T.u1:
    return T.u1(a < b)


@kernel
def _le(a: T.f32, b: T.f32) -> T.u1:
    return T.u1(a <= b)


@kernel
def _gt(a: T.f32, b: T.f32) -> T.u1:
    return T.u1(a > b)


@kernel
def _ge(a: T.f32, b: T.f32) -> T.u1:
    return T.u1(a >= b)


_COMPARE: Final = {"__lt__": _lt, "__le__": _le, "__gt__": _gt, "__ge__": _ge}


@held
def _compared(source: Tensor, name: str, other: float) -> Tensor:
    element = from_sketch(source.dtype)
    if not element.is_float or element.bits > 32 or isinstance(other, Tensor):
        raise TypeError(f"{name} compares a tensor of floats of at most 32 bits with a number; use a kernel for others")
    out = source.device._empty(T.u1, prod(source.shape))
    compare_scalar(flat(source), float(other), out, fn=_COMPARE[name])
    return out._reshape(source.shape)


def comparisons() -> dict[str, Callable[[Tensor, float], Tensor]]:
    """The host comparisons of a device tensor by name, which `HostTensor` takes."""
    return {name: _comparison(name) for name in _COMPARE}


def _comparison(name: str) -> Callable[[Tensor, float], Tensor]:
    def method(self: Tensor, other: float) -> Tensor:
        return _compared(self, name, other)

    return method
