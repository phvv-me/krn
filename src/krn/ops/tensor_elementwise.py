import warnings
from collections.abc import Callable
from math import prod
from typing import Final

from .. import Kernel, Tensor, Vector, items, kernel, math
from .. import types as T
from ..compiler.dtypes import Dtype, from_sketch
from ..errors import PerformanceWarning
from ..tracing import PACKAGE
from .held import held


@kernel
def map_unary[E: T.Scalar](x: Vector[E], out: Vector[E], fn: Kernel[[T.f32], T.f32]) -> None:
    """`fn` of every element in f32, rounded once to the element's own type."""
    for i in items(out):
        out[i] = fn(T.f32(x[i])).to(out.dtype)


@kernel
def map_binary[E: T.Scalar](x: Vector[E], y: Vector[E], out: Vector[E], fn: Kernel[[T.f32, T.f32], T.f32]) -> None:
    for i in items(out):
        out[i] = fn(T.f32(x[i]), T.f32(y[i])).to(out.dtype)


@kernel
def map_scalar[E: T.Scalar](x: Vector[E], s: T.f32, out: Vector[E], fn: Kernel[[T.f32, T.f32], T.f32]) -> None:
    for i in items(out):
        out[i] = fn(T.f32(x[i]), s).to(out.dtype)


@kernel
def compare_binary[E: T.Scalar](
    x: Vector[E], y: Vector[E], out: Vector[T.u1], fn: Kernel[[T.f32, T.f32], T.u1]
) -> None:
    for i in items(out):
        out[i] = fn(T.f32(x[i]), T.f32(y[i]))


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


@kernel
def _gelu[F: T.fp](v: F) -> F:
    return math.gelu(v)


@kernel
def _gelu_precise[F: T.fp](v: F) -> F:
    return math.gelu(v, method="precise")


@kernel
def map_same[E: T.ℂ](x: Vector[E], out: Vector[E], fn: Kernel[[E], E]) -> None:
    """`fn` of every element, computed and stored in the element's own type."""
    for i in items(out):
        out[i] = fn(x[i])


@kernel
def _tanh[E: T.ℂ](v: E) -> E:
    return math.tanh(v)


@kernel
def _tanh_precise[E: T.ℂ](v: E) -> E:
    return math.tanh(v, method="precise")


@kernel
def _tanh_native[E: T.ℂ](v: E) -> E:
    return math.tanh(v, method="native")


@kernel
def _exp[E: T.ℂ](v: E) -> E:
    return math.exp(v)


@kernel
def _exp_precise[E: T.ℂ](v: E) -> E:
    return math.exp(v, method="precise")


@kernel
def _exp_native[E: T.ℂ](v: E) -> E:
    return math.exp(v, method="native")


@kernel
def _log[E: T.ℂ](v: E) -> E:
    return math.log(v)


@kernel
def _log_precise[E: T.ℂ](v: E) -> E:
    return math.log(v, method="precise")


@kernel
def _log_native[E: T.ℂ](v: E) -> E:
    return math.log(v, method="native")


@kernel
def _sqrt[F: T.fp](v: F) -> F:
    return math.sqrt(v)


@kernel
def _sqrt_approx[F: T.fp](v: F) -> F:
    return math.sqrt(v, method="approx")


@kernel
def _sigmoid[F: T.fp](v: F) -> F:
    return math.sigmoid(v)


@kernel
def _sigmoid_precise[F: T.fp](v: F) -> F:
    return math.sigmoid(v, method="precise")


@kernel
def _silu[F: T.fp](v: F) -> F:
    return math.silu(v)


@kernel
def _silu_precise[F: T.fp](v: F) -> F:
    return math.silu(v, method="precise")


@kernel
def _relu(v: T.f32) -> T.f32:
    return math.relu(v)


@kernel
def _softplus[F: T.fp](v: F) -> F:
    return math.softplus(v)


@kernel
def _softplus_precise[F: T.fp](v: F) -> F:
    return math.softplus(v, method="precise")


@kernel
def _abs(v: T.f32) -> T.f32:
    return math.abs(v)


@kernel
def _erf(v: T.f32) -> T.f32:
    return math.erf(v)


@kernel
def _neg(v: T.f32) -> T.f32:
    return -v


@kernel
def _add(a: T.f32, b: T.f32) -> T.f32:
    return a + b


@kernel
def _sub(a: T.f32, b: T.f32) -> T.f32:
    return a - b


@kernel
def _mul(a: T.f32, b: T.f32) -> T.f32:
    return a * b


@kernel
def _div(a: T.f32, b: T.f32) -> T.f32:
    return a / b


@kernel
def _pow(a: T.f32, b: T.f32) -> T.f32:
    return a**b


@kernel
def _rsub(a: T.f32, b: T.f32) -> T.f32:
    return b - a


@kernel
def _rdiv(a: T.f32, b: T.f32) -> T.f32:
    return b / a


_UNARY: Final = {
    "relu": _relu,
    "abs": _abs,
    "erf": _erf,
    "neg": _neg,
}
_VERSIONS: Final = {
    "exp": {"approx": _exp, "precise": _exp_precise, "native": _exp_native},
    "gelu": {"approx": _gelu, "precise": _gelu_precise},
    "log": {"approx": _log, "precise": _log_precise, "native": _log_native},
    "sigmoid": {"approx": _sigmoid, "precise": _sigmoid_precise},
    "silu": {"approx": _silu, "precise": _silu_precise},
    "softplus": {"approx": _softplus, "precise": _softplus_precise},
    "sqrt": {"precise": _sqrt, "approx": _sqrt_approx},
    "tanh": {"approx": _tanh, "precise": _tanh_precise, "native": _tanh_native},
}
_BINARY: Final = {"add": _add, "sub": _sub, "mul": _mul, "div": _div, "pow": _pow}
_SCALAR: Final = {**_BINARY, "rsub": _rsub, "rdiv": _rdiv}
_COMPARE: Final = {"__lt__": _lt, "__le__": _le, "__gt__": _gt, "__ge__": _ge}


def _element(source: Tensor) -> Dtype:
    """The element type of `source`, which must be a float of at most 32 bits."""
    element = from_sketch(source.dtype)
    if not element.is_float or element.bits > 32:
        raise TypeError(f"elementwise takes a float of at most 32 bits, and this tensor is {element}")
    return element


def _row_major(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(prod(shape[i + 1 :]) for i in range(len(shape)))


def _flat(source: Tensor) -> Tensor:
    """`source` as one vector of its elements: the view itself when its elements are row-major, else a dense copy, which
    warns with its bytes (CONTRIBUTING rule 48: nothing is copied silently)."""
    if source.view.element_strides == _row_major(source.shape):
        return source._reshape((prod(source.shape),))
    element = from_sketch(source.dtype)
    count = prod(source.shape)
    warnings.warn(
        f"the elementwise op copies {count} {element} elements ({count * element.bits // 8} bytes) of a view of shape "
        f"{source.shape}, since its elements are not row-major, so each element is not read in place",
        PerformanceWarning,
        skip_file_prefixes=(PACKAGE,),
    )
    return source.copy()._reshape((count,))


def _matching(source: Tensor, other: Tensor, element: Dtype) -> None:
    """Refuses an operand of another element type or another shape, by name."""
    if (found := from_sketch(other.dtype)) != element:
        raise TypeError(
            f"elementwise takes one element type, and these are {element} and {found}: mixed types are refused, so "
            "convert one operand first"
        )
    if other.shape != source.shape:
        raise ValueError(
            f"elementwise takes tensors of one shape, and these are {tuple(source.shape)} and {tuple(other.shape)}: "
            "broadcasting is not built yet"
        )


@held
def _unary(source: Tensor, name: str) -> Tensor:
    _element(source)
    x = _flat(source)
    out = source.device._empty(source.dtype, x.shape[0])
    map_unary(x, out, fn=_UNARY[name])
    return out._reshape(source.shape)


@held
def _versioned(source: Tensor, name: str, method: str | None) -> Tensor:
    """`name` of every element of `source` in the version `method` names, in the element's own type."""
    method = method or next(iter(_VERSIONS[name]))
    if method not in _VERSIONS[name]:
        known = " and ".join(f"`{version}`" for version in _VERSIONS[name])
        raise ValueError(f"`{name}` has the methods {known}, not `{method}`")
    x = _flat(source)
    out = source.device._empty(source.dtype, x.shape[0])
    map_same(x, out, fn=_VERSIONS[name][method])
    return out._reshape(source.shape)


@held
def _binary(source: Tensor, op: str, other: Tensor | float) -> Tensor:
    element = _element(source)
    out = source.device._empty(source.dtype, prod(source.shape))
    if isinstance(other, Tensor):
        _matching(source, other, element)
        map_binary(_flat(source), _flat(other), out, fn=_BINARY[op])
    else:
        if (error := element.literal_error(other)) is not None:
            raise OverflowError(error)
        map_scalar(_flat(source), float(other), out, fn=_SCALAR[op])
    return out._reshape(source.shape)


@held
def _compared(source: Tensor, name: str, other: Tensor | float) -> Tensor:
    """The comparison `name` of every element of `source` with `other`, a bool tensor of its shape."""
    element = _element(source)
    out = source.device._empty(T.u1, prod(source.shape))
    if isinstance(other, Tensor):
        _matching(source, other, element)
        compare_binary(_flat(source), _flat(other), out, fn=_COMPARE[name])
    else:
        compare_scalar(_flat(source), float(other), out, fn=_COMPARE[name])
    return out._reshape(source.shape)


_BINARY_METHODS: Final = {
    "add": "add",
    "__add__": "add",
    "__radd__": "add",
    "sub": "sub",
    "__sub__": "sub",
    "__rsub__": "rsub",
    "mul": "mul",
    "__mul__": "mul",
    "__rmul__": "mul",
    "div": "div",
    "__truediv__": "div",
    "__rtruediv__": "rdiv",
    "pow": "pow",
    "__pow__": "pow",
}


def elementwise_methods() -> dict[str, Callable[..., Tensor]]:
    """The host elementwise methods of a device tensor by name, from the tables, which `HostTensor` takes."""
    unary = {name: _unary_method("neg" if name == "__neg__" else name) for name in [*_UNARY, *_VERSIONS, "__neg__"]}
    compared = {name: _compare_method(name) for name in _COMPARE}
    return unary | compared | {name: _binary_method(op) for name, op in _BINARY_METHODS.items()}


def _unary_method(name: str) -> Callable[..., Tensor]:
    def plain(self: Tensor) -> Tensor:
        return _unary(self, name)

    def versioned(self: Tensor, *, method: str | None = None) -> Tensor:
        return _versioned(self, name, method)

    return versioned if name in _VERSIONS else plain


def _compare_method(name: str) -> Callable[[Tensor, Tensor | float], Tensor]:
    def method(self: Tensor, other: Tensor | float) -> Tensor:
        return _compared(self, name, other)

    return method


def _binary_method(op: str) -> Callable[[Tensor, Tensor | float], Tensor]:
    def method(self: Tensor, other: Tensor | float) -> Tensor:
        return _binary(self, op, other)

    return method
