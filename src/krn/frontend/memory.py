from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum, auto
from operator import index
from types import CapsuleType
from typing import TYPE_CHECKING, NoReturn, Protocol, SupportsIndex, get_origin, overload, runtime_checkable
from typing import Literal as L

from ..types.numbers.floating import FloatingPoint, Selector
from ..types.numbers.integer import Integer, i32
from ..types.numbers.scalar import Scalar
from .declarations import intercepted_by_capture
from .records import AUTO, Auto
from .tensor import Tensor
from .tile import Rank, Tile

if TYPE_CHECKING:
    from ..runtime.api import Device

type Shape = SupportsIndex | Iterable[SupportsIndex]
type DeviceArg = Device | int | str | None

HOST_FACTORIES: dict[str, Callable[..., Tensor]] = {}


def shape_dims(shape: Shape) -> tuple[int, ...]:
    """Read concrete host extents from an integer or an iterable of integers."""
    if isinstance(shape, str | bytes | bytearray):
        raise TypeError("a tensor shape takes integer extents")
    if not isinstance(shape, tuple) and isinstance(shape, SupportsIndex):
        try:
            shape = (index(shape),)
        except TypeError:
            # NumPy arrays implement both protocols. Only an integer scalar has an index.
            if not isinstance(shape, Iterable):
                raise
    dims = tuple(map(index, shape))
    if any(extent < 0 for extent in dims):
        raise ValueError("a tensor shape requires nonnegative extents")
    return dims


def names_element(value: Shape | Tensor | type[Scalar] | Selector) -> bool:
    """Whether `value` names an element type rather than a shape: a scalar class, a selector, or a parametrized type
    such as `T.f32` (`fp[...]`), which is no class, and which a shape's reading would unpack."""
    return isinstance(value, type | Selector) or isinstance(get_origin(value), type)


def kernel_form_on_host(name: str, form: str, host: str) -> TypeError:
    """The refusal of a kernel form called on the host, which says what the form makes in a kernel and what to call on
    the host."""
    return TypeError(
        f"`{name}({form})` makes a register tile or a returned array inside a @kernel function; "
        f"on the host, call `{host}`"
    )


@runtime_checkable
class SupportsDLPack(Protocol):
    """The DLPack exchange standard that torch, jax, numpy and cupy implement, the one place a Protocol is right."""

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...


type Vector[E: Scalar, N = int] = Tensor[E, L[1]]
type Matrix[E: Scalar, R = int, C = int] = Tensor[E, L[2]]
type Tensor3[E: Scalar, A = int, B = int, C = int] = Tensor[E, L[3]]


class Space(StrEnum):
    """Where storage lives: the launch tensors, or a tile in registers, local, shared, cluster-shared or tensor memory.
    The facts each space promises are in `krn.compiler.memory_model`."""

    GLOBAL = auto()
    REGISTERS = auto()
    SHARED = auto()
    TENSOR_MEMORY = auto()
    LOCAL = auto()
    CLUSTER_SHARED = auto()

    @classmethod
    def of(cls, name: str) -> Space:
        """The space a name or a member stands for. An unknown name raises and lists the names there are."""
        try:
            return cls(name)
        except ValueError:
            raise ValueError(f"unknown space {name!r}: expected one of {', '.join(cls)}") from None

    @classmethod
    def on_chip(cls) -> str:
        """The spaces a tile or scratch array lives in, as messages name them: every space but global."""
        return ", ".join(space.value.replace("_", " ") for space in cls if space is not cls.GLOBAL)


type SpaceName = L["global", "registers", "shared", "tensor_memory", "local", "cluster_shared"]


@overload
def empty[E: Scalar](
    shape: SupportsIndex, dtype: type[E] | None = None, *, device: DeviceArg = None
) -> Tensor[E, L[1]]: ...
@overload
def empty[E: Scalar, R: Rank](
    shape: Iterable[SupportsIndex], dtype: type[E] | None = None, *, device: DeviceArg = None
) -> Tensor[E, R]: ...
def empty(shape: Shape, dtype: type[Scalar] | None = None, *, device: DeviceArg = None) -> Tensor:
    """A returned array of a kernel body: `out = empty(x.shape, dtype=T.f32)` is planned by the host for each launch and
    filled by the body, which writes each element once. `dtype` is optional: the first typed store gives it otherwise.
    """
    if names_element(shape):
        raise kernel_form_on_host("empty", "dtype, shape", "krn.empty(shape, dtype=..., device=...)")
    return HOST_FACTORIES["empty"](shape, dtype=dtype, device=device)


@overload
def empty_like[E: Scalar, R: Rank](
    x: Tensor[E, R], dtype: None = None, *, device: DeviceArg = None
) -> Tensor[E, R]: ...
@overload
def empty_like[E: Scalar, U: Scalar, R: Rank](
    x: Tensor[E, R], dtype: type[U], *, device: DeviceArg = None
) -> Tensor[U, R]: ...
def empty_like(x: Tensor, dtype: type[Scalar] | None = None, *, device: DeviceArg = None) -> Tensor:
    """A returned array of a kernel body with the shape of the array `x`, and `x`'s element type unless `dtype` names
    another; see `empty`. On the host, uninitialized memory with the shape and dtype of `x` on `device`."""
    if names_element(x):
        raise kernel_form_on_host("empty_like", "dtype, x", "krn.empty_like(x, dtype=..., device=...)")
    return HOST_FACTORIES["empty_like"](x, dtype=dtype, device=device)


@overload
def zeros[U: Scalar, R: Rank](
    dtype: type[U], /, *extent: int, space: Space | SpaceName = Space.REGISTERS
) -> Tile[U, R]: ...
@overload
def zeros[R: Rank](
    dtype: Selector, /, *extent: int, space: Space | SpaceName = Space.REGISTERS
) -> Tile[FloatingPoint, R]: ...
@overload
def zeros[R: Rank](
    rows: int, cols: int, /, *extent: int, space: Space | SpaceName = Space.REGISTERS
) -> Tile[FloatingPoint, R]: ...
@overload
def zeros[E: Scalar, R: Rank](
    shape: Shape, /, *, dtype: type[E] | None = None, device: DeviceArg = None
) -> Tensor[E, R]: ...
def zeros(
    shape_or_dtype: type[Scalar] | Selector | Shape,
    /,
    *extent: int,
    space: Space | SpaceName = Space.REGISTERS,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tile | Tensor:
    """A tile of zeros in a kernel body; the dtype may be a type or a selector such as `acc(f16)` or `fp.mmax(16)`, or
    left out (`zeros(64, 64)`) for an accumulator that its first accumulation types."""
    if names_element(shape_or_dtype) or extent or space != Space.REGISTERS:
        raise kernel_form_on_host("zeros", "dtype, *extent", "krn.zeros(shape, dtype=..., device=...)")
    return HOST_FACTORIES["zeros"](shape_or_dtype, dtype=dtype, device=device)


@overload
def full[E: Scalar, R: Rank](
    shape_or_dtype: Shape,
    value: bool | int | float,
    *,
    dtype: type[E] | None = None,
    device: DeviceArg = None,
) -> Tensor[E, R]: ...
@overload
def full[U: Scalar, R: Rank](
    shape_or_dtype: type[U], value: float, *extent: int, space: Space | SpaceName = Space.REGISTERS
) -> Tile[U, R]: ...
@overload
def full[R: Rank](
    shape_or_dtype: Selector, value: float, *extent: int, space: Space | SpaceName = Space.REGISTERS
) -> Tile[FloatingPoint, R]: ...
def full(
    shape_or_dtype: type[Scalar] | Selector | Shape,
    value: bool | int | float,
    *extent: int,
    space: Space | SpaceName = Space.REGISTERS,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tile | Tensor:
    """A tile of `value`, a Python number converted to the dtype with its range check, in registers or shared memory."""
    if names_element(shape_or_dtype) or extent or space != Space.REGISTERS:
        raise kernel_form_on_host("full", "dtype, value, *extent", "krn.full(shape, value, dtype=..., device=...)")
    return HOST_FACTORIES["full"](shape_or_dtype, value, dtype=dtype, device=device)


@overload
def eye[U: Scalar](dtype: type[U], rows: int, cols: int, /, offset: int = 0) -> Tile[U, L[2]]: ...
@overload
def eye(dtype: Selector, rows: int, cols: int, /, offset: int = 0) -> Tile[FloatingPoint, L[2]]: ...
@overload
def eye[E: Scalar](
    rows: int, cols: int | None = None, /, *, dtype: type[E] | None = None, device: DeviceArg = None
) -> Tensor[E, L[2]]: ...
def eye(
    dtype_or_rows: type[Scalar] | Selector | int,
    rows_or_cols: int | None = None,
    cols: int | None = None,
    /,
    offset: int = 0,
    *,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tile | Tensor:
    """A rank-two register tile with ones where the column is the row plus `offset`, and zeros elsewhere. On the host,
    `eye(n, m=None, dtype=..., device=...)` is the identity-like matrix of `n` rows and `m` columns on `device`."""
    if not isinstance(dtype_or_rows, int) or cols is not None or offset:
        raise kernel_form_on_host("eye", "dtype, rows, cols, offset", "krn.eye(n, m=None, dtype=..., device=...)")
    return HOST_FACTORIES["eye"](dtype_or_rows, rows_or_cols, dtype=dtype, device=device)


def acopy[T: Scalar, R: Rank](source: Tile[T, R]) -> NoReturn:
    """Issue the load of a slice without waiting for it: `a_next = acopy(a[rows, ks])`, then `await a_next`."""
    raise TypeError("acopy issues an asynchronous load inside a @kernel function; async kernels are not lowered yet")


@dataclass(frozen=True)
class Uniform:
    """Every warp loads and computes: a multi-stage ring of asynchronous copies (cp.async, direct-to-LDS)."""


UNIFORM = Uniform()


@dataclass(frozen=True)
class WarpSpecialized:
    """Producer warps move tiles, consumer warps multiply: TMA with barriers on sm_90a and sm_100a."""

    producers: int = 1
    consumers: int = 2


@dataclass(frozen=True)
class PingPong:
    """Two groups of waves alternate between loading and multiplying, which hides latency where there is no TMA."""

    groups: int = 2


type Schedule = Uniform | WarpSpecialized | PingPong


@overload
def arange(extent: int, axis: int = 0, /, *, rank: L[1] = 1, start: int | Integer = 0) -> Tile[i32, L[1]]: ...
@overload
def arange(extent: int, axis: int = 0, /, *, rank: L[2], start: int | Integer = 0) -> Tile[i32, L[2]]: ...
@overload
def arange[E: Scalar](
    start: int | float,
    stop: int | float | None = None,
    step: int | float = 1,
    /,
    *,
    dtype: type[E] | None = None,
    device: DeviceArg = None,
) -> Tensor[E, L[1]]: ...
def arange(
    extent_or_start: int | float,
    axis_or_stop: int | float | None = None,
    step: int | float = 1,
    /,
    *,
    rank: int | None = None,
    start: int | Integer | None = None,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tile | Tensor:
    """An int32 tile of rank `rank` that is `extent` long along `axis` and 1 elsewhere, holding `start` plus the index
    along `axis`."""
    if rank is not None or start is not None:
        raise kernel_form_on_host(
            "arange", "extent, axis, rank, start", "krn.arange(start, stop, step, dtype=..., device=...)"
        )
    return HOST_FACTORIES["arange"](extent_or_start, axis_or_stop, step, dtype=dtype, device=device)


def chunks(extent: int, tile: int) -> Iterator[slice]:
    """The tiles of an axis in order, as slices, with no overlap of loads and compute: `for cs in chunks(N, bn)`. It is
    the iterable of a kernel loop, which #api-exports dispatches; on the host it has no sequence to yield."""
    raise TypeError("chunks is the iterable of a kernel for loop: `for cs in chunks(N, bn)` inside a @kernel function")


def bounded(start: int | Integer, stop: int | Integer, capacity: int) -> slice:
    """The tile of `capacity` lanes from `start`, with the lanes at or past `stop` invalid: `x[r, bounded(k, K, bk)]`. A
    dot counts invalid operand lanes as zero and a store skips them."""
    intercepted_by_capture("bounded")


def pipelined(
    extent: int, tile: int, *, stages: int | None = None, schedule: Schedule | Auto = AUTO
) -> Iterator[slice]:
    """Software-pipeline a loop over the tiles of an axis, yielding each tile as a slice: `for ks in pipelined(K,
    bk)`. `stages` is how many tiles are in flight: left out, the compiler picks it for the target and the loop, and
    1 reads each tile as its step runs."""
    intercepted_by_capture("pipelined")
