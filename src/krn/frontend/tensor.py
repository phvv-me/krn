import operator
from collections.abc import Callable
from functools import cache
from math import prod
from types import CapsuleType
from typing import TYPE_CHECKING, Self, overload
from typing import Literal as L

from ..errors import LayoutError
from ..types.classes import Class
from ..types.numbers.floating import FloatingPoint, Selector, fp
from ..types.numbers.integer import Idx, Integer, i32, u1
from ..types.numbers.scalar import Ordered, Scalar
from ..types.rounding import Rounding
from .declarations import intercepted_by_capture
from .ein import Op
from .tile import HostMath, Rank

if TYPE_CHECKING:
    from .._devices.allocation import Allocation
    from .._internals.layout.view import ViewDescriptor
    from ..la.sparse.rows import Coo, Rows
    from ..la.sparse.structured import NM
    from ..layout import Layout
    from ..types.method import Method

if TYPE_CHECKING:
    import numpy as np

    from .. import math
    from ..runtime.api import Device
    from ..runtime.permission import Permission
    from .tile import Tile
else:
    math = HostMath()


@cache
def product_call() -> Callable[[Tensor | Rows | Coo | NM, Tensor | Rows], Tensor]:
    """Resolve the host operator once after the tensor and storage classes load."""
    from ..ops.product.call import product

    return product


@cache
def row_call() -> Callable[[Rows | Coo, Tensor | Rows], Tensor]:
    """Resolve the row operator once, keeping traced calls on the selection path."""
    from ..ops.held import Absent, Held
    from ..ops.product.call import packed_product, product

    assert isinstance(packed_product, Held)
    replay = packed_product.pair

    def apply(a: Rows | Coo, b: Tensor | Rows) -> Tensor:
        result = replay(a, b)
        return product(a, b) if result is Absent.ABSENT else result

    return apply


type Reduction = L["sum", "max", "min", "mean", "argmax", "argmin"]


class Tensor[E: Scalar, R: Rank = Rank, Storage = None]:
    """A logical tensor. The optional third kernel type argument declares its storage."""

    representation: Storage

    shape: tuple[int, ...]

    dtype: type[E]

    @property
    def device(self) -> Device:
        """The device whose memory this is; a launch refuses to read memory another device owns."""
        raise TypeError(
            f"{type(self).__name__} names no device: a device tensor from a backend does, so read its device there"
        )

    @property
    def strides(self) -> tuple[int, ...]:
        """The byte step along each axis of this tensor's storage."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to stride over")

    def __matmul__(self: Tensor[E, R], other: Tensor | Rows) -> Tensor:
        """Multiply two device matrices."""
        return product_call()(self, other)

    def map(self, fn: Callable[[E], E]) -> Tensor[E, R]:
        """`fn` of each element, in a kernel that returns the array: `return x.map(math.sqrt)`."""
        intercepted_by_capture("Tensor.map")

    @property
    def permission(self) -> Permission:
        """What a kernel may do with this tensor's memory, and whether the bytes are still a producer's."""
        raise TypeError(f"{type(self).__name__} names no device: a device tensor from a backend records its permission")

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        """The DLPack capsule of this tensor's memory, which a backend exports; a tensor naming no device has none."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no memory to export through DLPack")

    def __dlpack_device__(self) -> tuple[int, int]:
        """The DLPack device of this tensor's memory, which a backend names; a tensor that names no device has none."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no DLPack device")

    def __buffer__(self, flags: int) -> memoryview:
        """The buffer of this tensor's host memory, which a backend exports; a tensor that names no device has none."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no buffer to read")

    @property
    def T(self) -> Tensor[E, R]:
        """The transpose: the axes reversed, as `transpose` gives it."""
        return self.transpose()

    def transpose(self, *axes: int) -> Tensor[E, R]:
        """The axes permuted, reversed by default. A device tensor returns a view over the same storage, so no bytes
        move and a write through either tensor lands in both; a tensor that names no device has no storage to view."""
        raise TypeError(
            f"{type(self).__name__} names no device, so it has no storage to view: transpose a device tensor"
        )

    @property
    def layout(self) -> Layout:
        """The layout class of this array's storage: its axis order, unit axis, contiguity, broadcast axes, alignment
        and divisibility. A launch keys its specialization by it; a `RowMajor` or `Aligned[N]` assertion reads it."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage layout")

    @property
    def view(self) -> ViewDescriptor:
        """The view that addresses a device tensor's storage: its shape, element strides and offset."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage view")

    @property
    def allocation(self) -> Allocation:
        """Who allocated this tensor's bytes and which pool may take them back: the record the allocator keeps."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no allocation record")

    @property
    def _storage_id(self) -> int:
        """The identity of the storage record this tensor and every view of it share, which tells live tensors of one
        storage from others: a device's pool tensors share one `allocation` record, so it cannot."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage")

    @overload
    def argmax(self, axis: None = None, keepdims: L[False] = False) -> Tensor[i32, L[0]]: ...

    @overload
    def argmax(self, axis: int | None = None, *, keepdims: L[True]) -> Tensor[i32, R]: ...

    @overload
    def argmax(self, axis: int | None = None, keepdims: bool = False) -> Tensor[i32]: ...

    def argmax(self, axis: int | None = None, keepdims: bool = False) -> Tensor[i32]:
        """The position of the first largest element along `axis`, or in the flat tensor when it is None, as an int32
        tensor. A NaN ranks above every number, so the first NaN wins when a row has one; a tie keeps the lowest
        position."""
        return self._reduce("argmax", axis, keepdims)

    @overload
    def argmin(self, axis: None = None, keepdims: L[False] = False) -> Tensor[i32, L[0]]: ...

    @overload
    def argmin(self, axis: int | None = None, *, keepdims: L[True]) -> Tensor[i32, R]: ...

    @overload
    def argmin(self, axis: int | None = None, keepdims: bool = False) -> Tensor[i32]: ...

    def argmin(self, axis: int | None = None, keepdims: bool = False) -> Tensor[i32]:
        """The position of the first smallest element along `axis`, or in the flat tensor when it is None, as an int32
        tensor. A NaN ranks above every number, so the first NaN wins when a row has one; a tie keeps the lowest
        position."""
        return self._reduce("argmin", axis, keepdims)

    def copy(self) -> Tensor[E]:
        """A device copy in contiguous storage that the copy owns, so a view becomes a dense array of the same shape and
        values; a write to either tensor leaves the other. A tensor that names no device has no storage to copy."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to copy: copy a device tensor")

    @overload
    def max(self, axis: None = None, keepdims: L[False] = False) -> Tensor[E, L[0]]: ...

    @overload
    def max(self, axis: int | None = None, *, keepdims: L[True]) -> Tensor[E, R]: ...

    @overload
    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]: ...

    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]:
        """The maximum over `axis`, or over every axis when it is None, as a new device tensor."""
        return self._reduce("max", axis, keepdims)

    @overload
    def mean(self, axis: None = None, keepdims: L[False] = False) -> Tensor[E, L[0]]: ...

    @overload
    def mean(self, axis: int | None = None, *, keepdims: L[True]) -> Tensor[E, R]: ...

    @overload
    def mean(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]: ...

    def mean(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]:
        """The mean over `axis`, or over every axis when it is None, as a new device tensor. It accumulates as `sum`
        does and returns the operand's type; an integer mean is refused, since its quotient is not an integer."""
        return self._reduce("mean", axis, keepdims)

    @overload
    def min(self, axis: None = None, keepdims: L[False] = False) -> Tensor[E, L[0]]: ...

    @overload
    def min(self, axis: int | None = None, *, keepdims: L[True]) -> Tensor[E, R]: ...

    @overload
    def min(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]: ...

    def min(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]:
        """The minimum over `axis`, or over every axis when it is None, as a new device tensor."""
        return self._reduce("min", axis, keepdims)

    def prod(self) -> Tensor[E, L[0]]:
        """The product of every element, in a kernel: an integer wraps as its multiply does. A device tensor has no
        host form of it."""
        intercepted_by_capture("Tensor.prod")

    @overload
    def sum(self: Tensor[u1, R], axis: None = None, keepdims: L[False] = False) -> Tensor[i32, L[0]]: ...

    @overload
    def sum(self: Tensor[u1, R], axis: int | None = None, keepdims: bool = False) -> Tensor[i32]: ...

    @overload
    def sum(self, axis: None = None, keepdims: L[False] = False) -> Tensor[E, L[0]]: ...

    @overload
    def sum(self, axis: int | None = None, *, keepdims: L[True]) -> Tensor[E, R]: ...

    @overload
    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]: ...

    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor[E]:
        """The sum over `axis`, or over every axis when it is None, as a new device tensor of the operand's type. A
        float of at most 32 bits accumulates in f32, a float64 in f64, and an integer in its own type, so it wraps.
        Flags are counted, in i32."""
        return self._reduce("sum", axis, keepdims)

    def ein(self, expr: str, *others: Tensor, op: Op | None = None) -> Tensor[E]:
        """An index-string expression over this tensor and `others`, every axis named: `x.ein("b c -> c b")` is a view,
        `x.ein("a [b] -> a", op="sum")` reduces the bracketed axes with sum, mean, max or min, `a.ein("m n, n m -> m n",
        b, op="multiply")` combines two tensors elementwise with subtract or multiply, and `a.ein("m k, k n -> m n", b)`
        is the matrix product."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to reduce or view")

    def _reduce(self, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
        """The reduction `op` in a new device tensor, which a backend computes."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to reduce")

    @overload
    def reshape(self, length: int, /) -> Tensor[E, L[1]]: ...
    @overload
    def reshape(self, rows: int, columns: int, /) -> Tensor[E, L[2]]: ...
    @overload
    def reshape(self, first: int, second: int, third: int, /) -> Tensor[E, L[3]]: ...
    @overload
    def reshape(self, *shape: int) -> Tensor[E]: ...
    def reshape(self, *shape: int) -> Tensor[E]:
        """The same storage seen with another shape of as many elements."""
        shape = tuple(map(operator.index, shape))
        if any(extent < -1 for extent in shape) or shape.count(-1) > 1:
            raise LayoutError(f"reshape {shape} requires nonnegative extents and at most one inferred extent")
        if -1 in shape:
            known = prod(extent for extent in shape if extent != -1)
            size = prod(self.shape)
            if known == 0 or size % known:
                raise LayoutError(f"cannot infer an extent for reshape {self.shape} to {shape}")
            shape = tuple(size // known if extent == -1 else extent for extent in shape)
        return self._reshape(shape)

    def _reshape(self, shape: tuple[int, ...]) -> Tensor[E]:
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to view")

    def _alias(self, view: ViewDescriptor) -> Self:
        """The same storage seen through `view`."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to view")

    if TYPE_CHECKING:

        def __len__(self) -> int: ...

    @overload
    def __getitem__(self, index: Idx) -> E: ...

    @overload
    def __getitem__(self, index: tuple[Idx, ...]) -> E: ...

    @overload
    def __getitem__(self, index: slice) -> Tile[E, R]: ...

    @overload
    def __getitem__(self, index: tuple[Idx, slice] | tuple[slice, Idx]) -> Tile[E, L[1]]: ...

    @overload
    def __getitem__(self, index: tuple[slice, slice]) -> Tile[E, R]: ...

    @overload
    def __getitem__(
        self, index: tuple[Idx, Idx, slice] | tuple[Idx, slice, Idx] | tuple[slice, Idx, Idx]
    ) -> Tile[E, L[1]]: ...

    @overload
    def __getitem__(self, index: tuple[Idx, Idx, Idx, slice]) -> Tile[E, L[1]]: ...

    @overload
    def __getitem__(self, index: tuple[Idx, slice, slice]) -> Tile[E, L[2]]: ...

    @overload
    def __getitem__(self, index: tuple[slice, slice, slice]) -> Tile[E, R]: ...

    @overload
    def __getitem__(self, index: slice | tuple[Idx | slice, ...]) -> Tile[E, Rank]: ...

    def __getitem__(self, index: Idx | slice | tuple[Idx | slice, ...]) -> E | Tile[E, L[1]] | Tile[E, Rank]:
        """Slices keep the axes of the tensor, so a tile of `Tensor[f16, L[2]]` is a `Tile[f16, L[2]]`."""
        intercepted_by_capture("Tensor.__getitem__")

    def __setitem__(
        self, index: Idx | slice | tuple[Idx | slice, ...], value: Scalar | Tile | Tensor[E, L[0]] | complex
    ) -> None:
        """A store makes its value the element type the tensor holds; the compiler checks the shapes agree."""
        intercepted_by_capture("Tensor.__setitem__")

    def abs[T: Integer | FloatingPoint, D: Rank](self: Tensor[T, D]) -> Tensor[T, D]:
        """Absolute value."""
        return math.abs(self)

    def abs_[T: Integer | FloatingPoint, D: Rank](self: Tensor[T, D]) -> Tensor[T, D]:
        """In place: absolute value."""
        return math.abs(self)

    @overload
    def add[Q: Rank](self: Tensor[u1, Q], other: Tensor[u1, Q]) -> Tensor[i32, Q]: ...

    @overload
    def add(self, other: E | float) -> Tensor[E, R]: ...

    @overload
    def add[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[E, Q]: ...

    @overload
    def add(self: Tensor[E, L[2]], other: Tensor[E, L[1]]) -> Tensor[E, L[2]]: ...

    @overload
    def add(self: Tensor[E, L[1]], other: Tensor[E, L[2]]) -> Tensor[E, L[2]]: ...

    @overload
    def add[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D]) -> Tensor[E]: ...

    def add[T: Scalar, D: Rank](
        self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D] | E | float
    ) -> Tensor[T, Rank]:
        """X + other."""
        intercepted_by_capture("Tensor.add")

    def add_[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[E, R]:
        """In place: x + other."""
        intercepted_by_capture("Tensor.add_")

    def cbrt[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Cube root, in the version `method` names, as `math.cbrt`."""
        return math.cbrt(self, method=method)

    def cbrt_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: cube root, in the version `method` names."""
        intercepted_by_capture("Tensor.cbrt_")

    def ceil[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """Round toward plus infinity."""
        return math.ceil(self)

    def ceil_(self) -> Tensor[E, R]:
        """In place: round toward plus infinity."""
        intercepted_by_capture("Tensor.ceil_")

    def clip[T: Ordered, D: Rank](self: Tensor[T, D], low: T | float, high: T | float) -> Tensor[T, D]:
        """Limit every element to [low, high]."""
        return math.clip(self, low, high)

    def clip_[T: Ordered, D: Rank](self: Tensor[T, D], low: T | float, high: T | float) -> Tensor[T, D]:
        """In place: limit every element to [low, high]."""
        return math.clip(self, low, high)

    def cos[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Cosine, in the version `method` names, as `math.cos`."""
        return math.cos(self, method=method)

    def cos_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: cosine, in the version `method` names."""
        intercepted_by_capture("Tensor.cos_")

    @overload
    def div(self, other: E | float) -> Tensor[E, R]: ...

    @overload
    def div[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[E, Q]: ...

    @overload
    def div(self: Tensor[E, L[2]], other: Tensor[E, L[1]]) -> Tensor[E, L[2]]: ...

    @overload
    def div(self: Tensor[E, L[1]], other: Tensor[E, L[2]]) -> Tensor[E, L[2]]: ...

    @overload
    def div[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D]) -> Tensor[E]: ...

    def div[T: Scalar, D: Rank](
        self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D] | E | float
    ) -> Tensor[T, Rank]:
        """X / other."""
        intercepted_by_capture("Tensor.div")

    def div_[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[E, R]:
        """In place: x / other."""
        intercepted_by_capture("Tensor.div_")

    def erf[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """Error function."""
        return math.erf(self)

    def erf_(self) -> Tensor[E, R]:
        """In place: error function."""
        intercepted_by_capture("Tensor.erf_")

    def exp[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """E^x, in the version `method` names, as `math.exp`."""
        return math.exp(self, method=method)

    def exp10[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """10^x, in the version `method` names, as `math.exp10`."""
        return math.exp10(self, method=method)

    def exp10_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: 10^x, in the version `method` names."""
        intercepted_by_capture("Tensor.exp10_")

    def exp2[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """2^x, in the version `method` names, as `math.exp2`."""
        return math.exp2(self, method=method)

    def exp2_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: 2^x, in the version `method` names."""
        intercepted_by_capture("Tensor.exp2_")

    def exp_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: e^x, in the version `method` names."""
        intercepted_by_capture("Tensor.exp_")

    def expm1[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """E^x - 1, accurate near zero, in the version `method` names, as `math.expm1`."""
        return math.expm1(self, method=method)

    def expm1_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: e^x - 1, accurate near zero, in the version `method` names."""
        intercepted_by_capture("Tensor.expm1_")

    def floor[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """Round toward minus infinity."""
        return math.floor(self)

    def floor_(self) -> Tensor[E, R]:
        """In place: round toward minus infinity."""
        intercepted_by_capture("Tensor.floor_")

    def fma[F: fp, D: Rank](
        self: Tensor[F, D], b: Tensor[F, D] | F | float, c: Tensor[F, D] | F | float
    ) -> Tensor[F, D]:
        """X * b + c with one rounding."""
        return math.fma(self, b, c)

    def fma_[Q: Rank](self: Tensor[E, Q], b: Tensor[E, Q] | E | float, c: Tensor[E, Q] | E | float) -> Tensor[E, Q]:
        """In place: x * b + c with one rounding."""
        intercepted_by_capture("Tensor.fma_")

    def gelu[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """X * Phi(x), the exact Gaussian form, in the version `method` names, as `math.gelu`."""
        return math.gelu(self, method=method)

    def gelu_[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """In place: x * Phi(x), the exact Gaussian form, in the version `method` names."""
        return math.gelu(self, method=method)

    def log[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Natural logarithm, in the version `method` names, as `math.log`."""
        return math.log(self, method=method)

    def log10[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Base 10 logarithm, in the version `method` names, as `math.log10`."""
        return math.log10(self, method=method)

    def log10_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: base 10 logarithm, in the version `method` names."""
        intercepted_by_capture("Tensor.log10_")

    def log1p[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Log(1 + x), accurate near zero, in the version `method` names, as `math.log1p`."""
        return math.log1p(self, method=method)

    def log1p_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: log(1 + x), accurate near zero, in the version `method` names."""
        intercepted_by_capture("Tensor.log1p_")

    def log2[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Base 2 logarithm, in the version `method` names, as `math.log2`."""
        return math.log2(self, method=method)

    def log2_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: base 2 logarithm, in the version `method` names."""
        intercepted_by_capture("Tensor.log2_")

    def log_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: natural logarithm, in the version `method` names."""
        intercepted_by_capture("Tensor.log_")

    def log_softmax(self, axis: int = -1) -> Tensor[E, R]:
        """X - logsumexp(x) over an axis, computed stably; the shape is unchanged. Floats of at most 32 bits fold the
        sum in f32 and return their type."""
        intercepted_by_capture("Tensor.log_softmax")

    @overload
    def mul(self, other: E | float) -> Tensor[E, R]: ...

    @overload
    def mul[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[E, Q]: ...

    @overload
    def mul(self: Tensor[E, L[2]], other: Tensor[E, L[1]]) -> Tensor[E, L[2]]: ...

    @overload
    def mul(self: Tensor[E, L[1]], other: Tensor[E, L[2]]) -> Tensor[E, L[2]]: ...

    @overload
    def mul[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D]) -> Tensor[E]: ...

    def mul[T: Scalar, D: Rank](
        self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D] | E | float
    ) -> Tensor[T, Rank]:
        """X * other."""
        intercepted_by_capture("Tensor.mul")

    def mul_[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[E, R]:
        """In place: x * other."""
        intercepted_by_capture("Tensor.mul_")

    @overload
    def pow[F: fp, Q: Rank](self: Tensor[F, Q], other: F | float, *, method: Method | None = None) -> Tensor[F, Q]: ...

    @overload
    def pow[F: fp, Q: Rank](
        self: Tensor[F, Q], other: Tensor[F, Q], *, method: Method | None = None
    ) -> Tensor[F, Q]: ...

    @overload
    def pow[F: fp, D: Rank](
        self: Tensor[F, R], other: Tensor[F, D] | Tile[F, D], *, method: Method | None = None
    ) -> Tensor[F]: ...

    def pow[F: fp, D: Rank, U: Rank](
        self: Tensor[F, D], other: Tensor[F, U] | Tile[F, U] | F | float, *, method: Method | None = None
    ) -> Tensor[F, Rank]:
        """X ** other, in the version `method` names, as `math.pow`."""
        return math.pow(self, other, method=method)

    def pow_[F: fp, D: Rank](
        self: Tensor[F, D], other: Tensor[F, D] | F | float, *, method: Method | None = None
    ) -> Tensor[F, D]:
        """In place: x ** other, in the version `method` names."""
        return math.pow(self, other, method=method)

    def recip[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """1 / x, in the version `method` names, as `math.recip`."""
        return math.recip(self, method=method)

    def recip_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: 1 / x, in the version `method` names."""
        intercepted_by_capture("Tensor.recip_")

    def relu[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """Max(x, 0)."""
        return math.relu(self)

    def relu_[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """In place: max(x, 0)."""
        return math.relu(self)

    def replace_eq[T: Scalar, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """Value where x == threshold, else x."""
        return math.replace_eq(self, threshold, value)

    def replace_eq_[T: Scalar, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """In place: value where x == threshold, else x."""
        return math.replace_eq(self, threshold, value)

    def replace_ge[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """Value where x >= threshold, else x."""
        return math.replace_ge(self, threshold, value)

    def replace_ge_[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """In place: value where x >= threshold, else x."""
        return math.replace_ge(self, threshold, value)

    def replace_gt[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """Value where x > threshold, else x."""
        return math.replace_gt(self, threshold, value)

    def replace_gt_[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """In place: value where x > threshold, else x."""
        return math.replace_gt(self, threshold, value)

    def replace_le[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """Value where x <= threshold, else x."""
        return math.replace_le(self, threshold, value)

    def replace_le_[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """In place: value where x <= threshold, else x."""
        return math.replace_le(self, threshold, value)

    def replace_lt[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """Value where x < threshold, else x."""
        return math.replace_lt(self, threshold, value)

    def replace_lt_[T: Ordered, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """In place: value where x < threshold, else x."""
        return math.replace_lt(self, threshold, value)

    def replace_nan[F: fp, D: Rank, U: Rank](self: Tensor[F, D], value: Tensor[F, U] | F | float) -> Tensor[F, D]:
        """Value where x is NaN, else x; floats only."""
        return math.replace_nan(self, value)

    def replace_nan_[F: fp, D: Rank, U: Rank](self: Tensor[F, D], value: Tensor[F, U] | F | float) -> Tensor[F, D]:
        """In place: value where x is NaN, else x; floats only."""
        return math.replace_nan(self, value)

    def replace_ne[T: Scalar, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """Value where x != threshold, else x."""
        return math.replace_ne(self, threshold, value)

    def replace_ne_[T: Scalar, D: Rank, U: Rank](
        self: Tensor[T, D], threshold: Tensor[T, U] | T | float, value: Tensor[T, U] | T | float
    ) -> Tensor[T, D]:
        """In place: value where x != threshold, else x."""
        return math.replace_ne(self, threshold, value)

    def round(self: Tensor[E, R]) -> Tensor[E, R]:
        """Round half to even, as Python does; `round_away` rounds ties away from zero."""
        return math.round(self)

    def round_(self: Tensor[E, R]) -> Tensor[E, R]:
        """In place: round half to even."""
        return math.round(self)

    def round_away[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """Round half away from zero, as C's round does; `round` rounds ties to even."""
        return math.round_away(self)

    def round_away_[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """In place: round half away from zero."""
        return math.round_away(self)

    def rsqrt[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Reciprocal square root, in the version `method` names, as `math.rsqrt`."""
        return math.rsqrt(self, method=method)

    def rsqrt_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: reciprocal square root, in the version `method` names."""
        intercepted_by_capture("Tensor.rsqrt_")

    def sigmoid[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """1 / (1 + e^-x), in the version `method` names, as `math.sigmoid`."""
        return math.sigmoid(self, method=method)

    def sigmoid_[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """In place: 1 / (1 + e^-x), in the version `method` names."""
        return math.sigmoid(self, method=method)

    def silu[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """X * sigmoid(x), in the version `method` names, as `math.silu`."""
        return math.silu(self, method=method)

    def silu_[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """In place: x * sigmoid(x), in the version `method` names."""
        return math.silu(self, method=method)

    def sin[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Sine, in the version `method` names, as `math.sin`."""
        return math.sin(self, method=method)

    def sin_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: sine, in the version `method` names."""
        intercepted_by_capture("Tensor.sin_")

    def cumprod(self, axis: int = -1) -> Tensor[E]:
        """The running product along an axis, in a new device tensor of the same shape and type. Floats of at most 32
        bits accumulate in f32, and an integer wraps in its own type."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to scan")

    def cumsum[D: Scalar](
        self,
        axis: int = -1,
        *,
        exclusive: bool = False,
        reverse: bool = False,
        where: Tensor[u1] | None = None,
        dtype: type[D] | None = None,
    ) -> Tensor[E | D]:
        """The running sum along an axis, in a new device tensor of the same shape, and of its type unless `dtype` names
        another."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to scan")

    def softmax(self, axis: int = -1) -> Tensor[E]:
        """E^x / sum(e^x) over an axis, computed stably, in a new device tensor of the same shape and type. Floats of at
        most 32 bits sum in f32."""
        raise TypeError(f"{type(self).__name__} names no device, so it has no storage to scan")

    def softplus[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Log(1 + e^x), in the version `method` names, as `math.softplus`."""
        return math.softplus(self, method=method)

    def softplus_[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """In place: log(1 + e^x), in the version `method` names."""
        return math.softplus(self, method=method)

    def is_[S: Scalar, D: Rank](self: Tensor[S, D], classes: Class) -> Tensor[u1, D]:
        """Whether each element is in one of the IEEE 754 classes `classes` names: `x.is_(T.nan | T.inf)`."""
        return math.is_(self, classes)

    def sqrt[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Square root, in the version `method` names, as `math.sqrt`."""
        return math.sqrt(self, method=method)

    def sqrt_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: square root, in the version `method` names."""
        intercepted_by_capture("Tensor.sqrt_")

    @overload
    def sub(self, other: E | float) -> Tensor[E, R]: ...

    @overload
    def sub[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[E, Q]: ...

    @overload
    def sub(self: Tensor[E, L[2]], other: Tensor[E, L[1]]) -> Tensor[E, L[2]]: ...

    @overload
    def sub(self: Tensor[E, L[1]], other: Tensor[E, L[2]]) -> Tensor[E, L[2]]: ...

    @overload
    def sub[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D]) -> Tensor[E]: ...

    def sub[T: Scalar, D: Rank](
        self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D] | E | float
    ) -> Tensor[T, Rank]:
        """X - other."""
        intercepted_by_capture("Tensor.sub")

    def sub_[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[E, R]:
        """In place: x - other."""
        intercepted_by_capture("Tensor.sub_")

    def tanh[F: fp, D: Rank](self: Tensor[F, D], *, method: Method | None = None) -> Tensor[F, D]:
        """Hyperbolic tangent, in the version `method` names, as `math.tanh`."""
        return math.tanh(self, method=method)

    def tanh_(self, *, method: Method | None = None) -> Tensor[E, R]:
        """In place: hyperbolic tangent, in the version `method` names."""
        intercepted_by_capture("Tensor.tanh_")

    def numpy(self) -> np.ndarray:
        """A host copy of the tensor, after the work that produced it has run; a failure of that work is raised here."""
        raise TypeError(
            f"{type(self).__name__} has no host copy: a device tensor from a backend copies to the host, so call "
            "numpy() on that"
        )

    def item(self) -> bool | int | float:
        """The one element of a tensor of one element, as a Python number, after the work that produced it has run."""
        values = self.numpy()
        if values.size != 1:
            raise ValueError(f"item() reads one element, and this tensor has {values.size}; index it or call numpy()")
        return values.item()

    def trunc[F: fp, D: Rank](self: Tensor[F, D]) -> Tensor[F, D]:
        """Round toward zero."""
        return math.trunc(self)

    def trunc_(self) -> Tensor[E, R]:
        """In place: round toward zero."""
        intercepted_by_capture("Tensor.trunc_")

    @overload
    def where[Q: Rank](
        self: Tensor[E, Q], condition: Tensor[u1, Q] | Callable[[Tensor[E, Q]], Tensor[u1, Q]], other: E | float
    ) -> Tensor[E, Q]: ...

    @overload
    def where[Q: Rank](
        self: Tensor[E, Q],
        condition: Tensor[u1, Q] | Callable[[Tensor[E, Q]], Tensor[u1, Q]],
        other: Tensor[E, Q],
    ) -> Tensor[E, Q]: ...

    @overload
    def where[Q: Rank, D: Rank, U: Rank](
        self: Tensor[E, Q], condition: Tensor[u1, D] | Callable[[Tensor[E, Q]], Tensor[u1, D]], other: Tensor[E, U]
    ) -> Tensor[E]: ...

    def where[Q: Rank, D: Rank, U: Rank](
        self: Tensor[E, Q],
        condition: Tensor[u1, D] | Callable[[Tensor[E, Q]], Tensor[u1, D]],
        other: Tensor[E, U] | E | float,
    ) -> Tensor[E]:
        """Elementwise `x` where the condition holds, else `other`; the shape rule is the one of `add`."""
        mask = condition if isinstance(condition, Tensor) else condition(self)
        return math.where(mask, self, other)

    def where_[Q: Rank](
        self: Tensor[E, Q],
        condition: Tensor[u1, Q] | Callable[[Tensor[E, Q]], Tensor[u1, Q]],
        other: Tensor[E, Q] | E | float,
    ) -> Tensor[E, Q]:
        """In place: elementwise `x` where the condition holds, else `other`; the shape is the receiver's."""
        mask = condition if isinstance(condition, Tensor) else condition(self)
        return math.where(mask, self, other)

    @overload
    def __lt__(self, other: E | float) -> Tensor[u1, R]: ...

    @overload
    def __lt__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[u1, Q]: ...

    @overload
    def __lt__[D: Rank](self, other: Tensor[E, D] | Tile[E, D]) -> Tensor[u1]: ...

    def __lt__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[u1]:
        """X < other, elementwise: a bool tensor."""
        intercepted_by_capture("Tensor.__lt__")

    @overload
    def __le__(self, other: E | float) -> Tensor[u1, R]: ...

    @overload
    def __le__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[u1, Q]: ...

    @overload
    def __le__[D: Rank](self, other: Tensor[E, D] | Tile[E, D]) -> Tensor[u1]: ...

    def __le__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[u1]:
        """X <= other, elementwise: a bool tensor."""
        intercepted_by_capture("Tensor.__le__")

    @overload
    def __gt__(self, other: E | float) -> Tensor[u1, R]: ...

    @overload
    def __gt__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[u1, Q]: ...

    @overload
    def __gt__[D: Rank](self, other: Tensor[E, D] | Tile[E, D]) -> Tensor[u1]: ...

    def __gt__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[u1]:
        """X > other, elementwise: a bool tensor."""
        intercepted_by_capture("Tensor.__gt__")

    @overload
    def __ge__(self, other: E | float) -> Tensor[u1, R]: ...

    @overload
    def __ge__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[u1, Q]: ...

    @overload
    def __ge__[D: Rank](self, other: Tensor[E, D] | Tile[E, D]) -> Tensor[u1]: ...

    def __ge__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[u1]:
        """X >= other, elementwise: a bool tensor."""
        intercepted_by_capture("Tensor.__ge__")

    def neg(self) -> Tensor[E, R]:
        """Negation, the same as `-x`."""
        intercepted_by_capture("Tensor.neg")

    def __neg__(self) -> Tensor[E, R]:
        intercepted_by_capture("Tensor.__neg__")

    def __radd__(self, other: E | float) -> Tensor[E, R]:
        intercepted_by_capture("Tensor.__radd__")

    def __rmul__(self, other: E | float) -> Tensor[E, R]:
        intercepted_by_capture("Tensor.__rmul__")

    def __rsub__(self, other: E | float) -> Tensor[E, R]:
        intercepted_by_capture("Tensor.__rsub__")

    def __rtruediv__(self, other: E | float) -> Tensor[E, R]:
        intercepted_by_capture("Tensor.__rtruediv__")

    __add__ = add

    __sub__ = sub

    __mul__ = mul

    __truediv__ = div

    __pow__ = pow

    @overload
    def to[U: Scalar](self, dtype: type[U], rounding: Rounding | None = None) -> Tile[U, R]: ...

    @overload
    def to(self, dtype: Selector, rounding: Rounding | None = None) -> Tile[FloatingPoint, R]: ...

    def to[U: Scalar](
        self, dtype: type[U] | Selector, rounding: Rounding | None = None
    ) -> Tile[U, R] | Tile[FloatingPoint, R]:
        """Convert every element of the tensor into a tile of the new type, toward the side `rounding` names."""
        intercepted_by_capture("Tensor.to")


def ein(expr: str, *operands: Tensor, op: Op | None = None) -> Tensor:
    """`operands[0].ein(expr, *operands[1:], op=op)`: the index-string expression of `Tensor.ein` with the inputs named
    in order. The tensors must already be on a device, since a NumPy array is refused rather than uploaded."""
    if not operands:
        raise TypeError(f"krn.ein({expr!r}) names no tensor: pass the inputs in the order of the expression")
    for index, operand in enumerate(operands, start=1):
        if not isinstance(operand, Tensor):
            raise TypeError(
                f"krn.ein takes device tensors, and input {index} is a {type(operand).__name__}: krn.ein "
                "never uploads, so copy the array to a device with krn.tensor(array) first"
            )
    return operands[0].ein(expr, *operands[1:], op=op)
