from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum, auto
from types import CapsuleType
from typing import TYPE_CHECKING, NoReturn, Protocol, overload, runtime_checkable
from typing import Literal as L

from ..quantization import BlockFormat
from ..types.numbers.floating import FloatingPoint, Selector, f32
from ..types.numbers.integer import Integer, i32, u8
from ..types.numbers.scalar import Scalar
from .declarations import intercepted_by_capture
from .records import AUTO, Auto, Const, struct
from .tensor import Tensor
from .tile import Rank, Tile

if TYPE_CHECKING:
    from ..runtime.api import Device

type DeviceArg = Device | int | str | None

HOST_FACTORIES: dict[str, Callable[..., Tensor]] = {}


def kernel_form_on_host(name: str, form: str, host: str) -> TypeError:
    """The refusal of a kernel form called on the host, which says what the form makes in a kernel and what to call on
    the host."""
    return TypeError(
        f"`{name}({form})` makes a register tile or a returned array inside a @kernel function; "
        f"on the host, call `{host}`"
    )


class QTile[F: BlockFormat, R: Rank = Rank]:
    """A tile of block-scaled codes: the type sketch of the block-scaled operations, which are not built. They wait for
    #quant-products, and the class folds into `Tile` with the element formats (CONTRIBUTING rule 46)."""

    fmt: F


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


@struct
class QMatrix[F: BlockFormat]:
    """Packed codes and scales of a matrix whose blocks run along its contraction axis."""

    fmt: Const[F]
    shape: tuple[int, int]
    codes: Matrix[u8]
    scales: Matrix[u8]
    tensor_scale: Vector[f32]


class Space(StrEnum):
    """Where storage lives: the launch tensors, or a tile in registers, local, shared, cluster-shared or tensor memory.
    The facts each space promises are in `krn.compiler.memory_model`.

    A literal name and its member are the same space, and every factory accepts both through `of`. A tile's default is
    the cheapest place the target offers; a kernel names another on purpose.
    """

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
def empty[E: Scalar](shape: int, dtype: type[E] | None = None, *, device: DeviceArg = None) -> Tensor[E, L[1]]: ...
@overload
def empty[E: Scalar, R: Rank](
    shape: tuple[int, ...], dtype: type[E] | None = None, *, device: DeviceArg = None
) -> Tensor[E, R]: ...
def empty(shape: int | tuple[int, ...], dtype: type[Scalar] | None = None, *, device: DeviceArg = None) -> Tensor:
    """A returned array of a kernel body: `out = empty(x.shape, dtype=T.f32)` is planned by the host for each launch and
    filled by the body, which writes each element once. `dtype` is optional: the first typed store gives it otherwise.
    On the host it is uninitialized memory of `shape` on `device`, float32 unless `dtype` names another type."""
    if not isinstance(shape, int | tuple):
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
    if isinstance(x, type | Selector):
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
    shape: int | tuple[int, ...], /, *, dtype: type[E] | None = None, device: DeviceArg = None
) -> Tensor[E, R]: ...
def zeros(
    shape_or_dtype: type[Scalar] | Selector | int | tuple[int, ...],
    /,
    *extent: int,
    space: Space | SpaceName = Space.REGISTERS,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tile | Tensor:
    """A tile of zeros in a kernel body; the dtype may be a type or a selector such as `acc(f16)` or `fp.mmax(16)`, or
    left out (`zeros(64, 64)`) for an accumulator that its first accumulation types. On the host, `zeros(shape,
    dtype=..., device=...)` is a tensor of zeros on `device`, float32 unless `dtype` names another."""
    if not isinstance(shape_or_dtype, int | tuple) or extent or space != Space.REGISTERS:
        raise kernel_form_on_host("zeros", "dtype, *extent", "krn.zeros(shape, dtype=..., device=...)")
    return HOST_FACTORIES["zeros"](shape_or_dtype, dtype=dtype, device=device)


@overload
def full[E: Scalar, R: Rank](
    shape_or_dtype: int | tuple[int, ...],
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
    shape_or_dtype: type[Scalar] | Selector | int | tuple[int, ...],
    value: bool | int | float,
    *extent: int,
    space: Space | SpaceName = Space.REGISTERS,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tile | Tensor:
    """A tile of `value`, a Python number converted to the dtype with its range check, in registers or shared memory.
    With a shape, `out = full(x.shape, value, dtype=T.f32)` is a returned array that the host fills before the launch,
    so the body may write part of it or accumulate into it; its `dtype` is keyword-only and required in a kernel body.
    On the host, `full(shape, value, dtype=..., device=...)` is a tensor of `shape` filled with `value` on `device`."""
    if not isinstance(shape_or_dtype, int | tuple) or extent or space != Space.REGISTERS:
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


def copy[T: Scalar, R: Rank](source: Tile[T, R]) -> NoReturn:
    """Issue the load of a slice without waiting for it: `a_next = copy(a[rows, ks])`, then `await a_next`. Asynchronous
    copies are not lowered yet (#memory-async), so a kernel that calls it is refused at capture; on the host there is no
    load to issue."""
    raise TypeError("copy issues an asynchronous load inside a @kernel function; async kernels are not lowered yet")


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
    along `axis`. `arange(bq, 0, rank=2, start=q0)` is a column of query positions, `arange(bk, 1, rank=2)` a row of key
    positions, and their comparison a causal mask. On the host,
    `arange(start, stop=None, step=1, dtype=..., device=...)`
    is the torch-like range: int64 for ints and float32 for floats, unless `dtype` names another type."""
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
    """The tile of `capacity` lanes from `start`, with the lanes at or past `stop` invalid: `x[r, bounded(k, K, bk)]`.
    A dot counts invalid operand lanes as zero and a store skips them. `capacity` is the tile width, a capture-time
    constant; `stop` may be a runtime value, which `start:stop` cannot take without a capacity."""
    intercepted_by_capture("bounded")


def pipelined(
    extent: int, tile: int, *, stages: int | Auto = AUTO, schedule: Schedule | Auto = AUTO
) -> Iterator[slice]:
    """Software-pipeline a loop over the tiles of an axis, yielding each tile as a slice: `for ks in pipelined(K, bk)`.

    Loads of tile i+stages-1 overlap the compute of tile i. `AUTO` (the default) lets the compiler choose the depth
    from the shared memory of the target and the tile sizes in use, and the schedule from what the target offers
    (`Uniform` where there is no bulk copy, `WarpSpecialized` where there is). A value you pass is a request, not a
    hint: the compiler rejects a schedule the target cannot run (`WarpSpecialized` needs `Feature.BULK_COPY`).
    """
    intercepted_by_capture("pipelined")
