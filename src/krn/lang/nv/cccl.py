import weakref
from collections.abc import Callable
from functools import cache
from math import prod
from types import ModuleType

import numpy as np

from ..._internals.budget import BoundedMap
from ..._internals.cuda import libraries
from ...facts.targets import NV
from ...frontend.memory import Tensor
from ...layout import layout_of
from ...runtime.api import Stream
from ...runtime.arguments import numpy_dtype
from ...types.numbers.floating import f32, f64
from ...types.numbers.integer import i32, i64, u32, u64

TYPES = (f32, f64, i32, i64, u32, u64)


def library() -> ModuleType | None:
    """The parallel algorithms of CUDA-Python (`cuda.compute`, from the `cuda-cccl` wheel), None where it is absent."""
    return libraries._binding("cuda.compute")


def takes(x: Tensor) -> bool:
    """Whether the device scan sums `x`: an NVIDIA device, dense memory of a type whose sum folds in the type itself,
    and the wheel in the environment."""
    layout = layout_of(x)
    return (
        isinstance(x.device.target, NV)
        and x.dtype in TYPES
        and layout.contiguous
        and layout.row_major
        and library() is not None
    )


class Array:
    """A dense device tensor as `cuda.compute` reads an array: the CUDA array interface, with a NumPy dtype."""

    def __init__(self, tensor: Tensor) -> None:
        if not isinstance(tensor, libraries.CUDAArray):
            raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
        self.dtype = numpy_dtype(tensor.dtype)
        self.__cuda_array_interface__ = {**tensor.__cuda_array_interface__, "typestr": self.dtype.str, "strides": None}
        self.shape = tuple(tensor.shape)
        self.size = prod(self.shape)


class Queue:
    """One of our streams as `cuda.compute` takes a stream: the CUDA stream protocol."""

    def __init__(self, stream: Stream) -> None:
        self.handle = libraries.handle(stream)

    def __cuda_stream__(self) -> tuple[int, int]:
        return 0, self.handle


@cache
def _zero(dtype: np.dtype) -> np.ndarray:
    """What a sum starts from, as the one-element array the scan reads its initial value from."""
    return np.zeros(1, dtype)


class Workspace:
    """The first `nbytes` of a stream's scratch buffer as `cuda.compute` takes temporary storage: its size and its
    address."""

    def __init__(self, address: int, nbytes: int) -> None:
        self.nbytes, self._address = nbytes, address

    def data_ptr(self) -> int:
        return self._address


class Session:
    """The scans of one thread: the scan object of each element type and kind, built once and called again, the bytes
    of temporary storage it asked for at each length, and the scratch buffer of each stream."""

    def __init__(self) -> None:
        self.scans: dict[tuple[np.dtype, bool], Callable[..., int]] = {}
        self.sizes: BoundedMap[tuple[np.dtype, bool, int], int] = BoundedMap()
        self.scratch: weakref.WeakKeyDictionary[Stream, libraries.Scratch] = weakref.WeakKeyDictionary()

    def workspace(self, stream: Stream, nbytes: int) -> tuple[Tensor, Workspace]:
        """The scratch buffer of `stream`, grown to `nbytes`, and those bytes of it as temporary storage."""
        try:
            scratch = self.scratch[stream]
        except KeyError:
            scratch = self.scratch[stream] = libraries.Scratch(stream.device)
        address = scratch.at_least(nbytes)
        return scratch.buffer, Workspace(address, nbytes)


_sessions = libraries.PerThread(Session)


def cumsum(x: Tensor, out: Tensor, stream: Stream, *, exclusive: bool) -> None:
    """Queue the running sum of the vector `x` into `out` on `stream`: the device scan in one pass over the elements,
    the sum of those before each one when `exclusive`. The operands and the scratch are kept until it completes."""
    api = library()
    assert api is not None
    held, session = Array(x), _sessions()
    kind = (held.dtype, exclusive)
    operands = {
        "d_in": held,
        "d_out": Array(out),
        "op": api.OpKind.PLUS,
        "init_value": _zero(held.dtype),
        "num_items": held.size,
        "stream": Queue(stream),
    }
    try:
        scan = session.scans[kind]
    except KeyError:
        make = api.make_exclusive_scan if exclusive else api.make_inclusive_scan
        scan = session.scans[kind] = make(
            d_in=held, d_out=operands["d_out"], op=api.OpKind.PLUS, init_value=operands["init_value"]
        )
    try:
        nbytes = session.sizes[*kind, held.size]
    except KeyError:
        nbytes = session.sizes[*kind, held.size] = scan(temp_storage=None, **operands)
    scratch, storage = session.workspace(stream, nbytes)
    scan(temp_storage=storage, **operands)
    stream.keep(x, out, scratch)
