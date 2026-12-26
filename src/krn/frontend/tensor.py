import operator
from collections.abc import Callable
from functools import cache
from math import prod
from types import CapsuleType
from typing import TYPE_CHECKING, Self, overload
from typing import Literal as L

from ..errors import LayoutError
from ..types.numbers.floating import fp
from ..types.numbers.integer import Idx, i32, u1
from ..types.numbers.scalar import Scalar
from ..types.rounding import Rounding
from .declarations import intercepted_by_capture
from .fluent import Fluent
from .tile import Rank

if TYPE_CHECKING:
    from .._devices.allocation import Allocation
    from .._internals.layout.view import ViewDescriptor
    from ..la.sparse.rows import Coo, Rows
    from ..la.sparse.structured import NM
    from ..layout import Layout

if TYPE_CHECKING:
    import numpy as np

    from ..runtime.api import Device
    from ..runtime.permission import Permission
    from .tile import Tile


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


class Tensor[E: Scalar, R: Rank = Rank, Storage = None](Fluent[E]):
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
        """The layout class of this array's storage, which a launch keys its specialization by: its axis order, unit
        axis, contiguity, broadcast axes and whether a 32-bit offset reaches it."""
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

    def log_softmax(self, axis: int = -1) -> Tensor[E, R]:
        """X - logsumexp(x) over an axis, computed stably; the shape is unchanged. Floats of at most 32 bits fold the
        sum in f32 and return their type."""
        intercepted_by_capture("Tensor.log_softmax")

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

    @overload
    def __add__[Q: Rank](self: Tensor[u1, Q], other: Tensor[u1, Q]) -> Tensor[i32, Q]: ...

    @overload
    def __add__(self, other: E | float) -> Tensor[E, R]: ...

    @overload
    def __add__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[E, Q]: ...

    @overload
    def __add__(self: Tensor[E, L[2]], other: Tensor[E, L[1]]) -> Tensor[E, L[2]]: ...

    @overload
    def __add__(self: Tensor[E, L[1]], other: Tensor[E, L[2]]) -> Tensor[E, L[2]]: ...

    @overload
    def __add__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D]) -> Tensor[E]: ...

    def __add__[T: Scalar, D: Rank](
        self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D] | E | float
    ) -> Tensor[T, Rank]:
        intercepted_by_capture("an operator of Tensor")

    @overload
    def __sub__(self, other: E | float) -> Tensor[E, R]: ...

    @overload
    def __sub__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[E, Q]: ...

    @overload
    def __sub__(self: Tensor[E, L[2]], other: Tensor[E, L[1]]) -> Tensor[E, L[2]]: ...

    @overload
    def __sub__(self: Tensor[E, L[1]], other: Tensor[E, L[2]]) -> Tensor[E, L[2]]: ...

    @overload
    def __sub__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D]) -> Tensor[E]: ...

    def __sub__[T: Scalar, D: Rank](
        self, other: Tensor[E, D] | Tile[E, D] | Tensor[u1, D] | Tile[u1, D] | E | float
    ) -> Tensor[T, Rank]:
        intercepted_by_capture("an operator of Tensor")

    @overload
    def __lt__(self, other: E | float) -> Tensor[u1, R]: ...

    @overload
    def __lt__[Q: Rank](self: Tensor[E, Q], other: Tensor[E, Q]) -> Tensor[u1, Q]: ...

    @overload
    def __lt__[D: Rank](self, other: Tensor[E, D] | Tile[E, D]) -> Tensor[u1]: ...

    def __lt__[D: Rank](self, other: Tensor[E, D] | Tile[E, D] | E | float) -> Tensor[u1]:
        intercepted_by_capture("a comparison of Tensor")

    @overload
    def __pow__[F: fp, Q: Rank](self: Tensor[F, Q], other: Tensor[F, Q] | F | float) -> Tensor[F, Q]: ...

    @overload
    def __pow__[F: fp, D: Rank](self: Tensor[F, R], other: Tensor[F, D] | Tile[F, D]) -> Tensor[F]: ...

    def __pow__[F: fp, D: Rank, U: Rank](
        self: Tensor[F, D], other: Tensor[F, U] | Tile[F, U] | F | float
    ) -> Tensor[F, Rank]:
        intercepted_by_capture("an operator of Tensor")

    def __neg__(self) -> Tensor[E, R]:
        intercepted_by_capture("an operator of Tensor")

    def __radd__(self, other: E | float) -> Tensor[E, R]:
        intercepted_by_capture("an operator of Tensor")

    __mul__ = __truediv__ = __sub__

    __le__ = __gt__ = __ge__ = __lt__

    __rmul__ = __rsub__ = __rtruediv__ = __radd__

    def to[U: Scalar](self, dtype: type[U], rounding: Rounding | None = None) -> Tile[U, R]:
        """Convert every element of the tensor into a tile of the new type, toward the side `rounding` names."""
        intercepted_by_capture("Tensor.to")
