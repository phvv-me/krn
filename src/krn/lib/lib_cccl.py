from functools import cache
from math import prod
from types import ModuleType

import numpy as np

from ..facts.targets import NV
from ..frontend.memory import Tensor
from ..layout import layout_of
from ..runtime.api import Stream
from ..runtime.arguments import numpy_dtype
from ..types.numbers.floating import f32, f64
from ..types.numbers.integer import i32, i64, u32, u64
from . import lib_nv

TYPES = (f32, f64, i32, i64, u32, u64)


def library() -> ModuleType | None:
    """The parallel algorithms of CUDA-Python (`cuda.compute`, from the `cuda-cccl` wheel), None where it is absent."""
    return lib_nv._binding("cuda.compute")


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
        if not isinstance(tensor, lib_nv.CUDAArray):
            raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
        self.dtype = numpy_dtype(tensor.dtype)
        self.__cuda_array_interface__ = {**tensor.__cuda_array_interface__, "typestr": self.dtype.str, "strides": None}
        self.shape = tuple(tensor.shape)
        self.size = prod(self.shape)


class Queue:
    """One of our streams as `cuda.compute` takes a stream: the CUDA stream protocol."""

    def __init__(self, stream: Stream) -> None:
        self.handle = lib_nv.handle(stream)

    def __cuda_stream__(self) -> tuple[int, int]:
        return 0, self.handle


@cache
def _zero(dtype: np.dtype) -> np.ndarray:
    """What a sum starts from, as the one-element array the scan reads its initial value from."""
    return np.zeros(1, dtype)


def cumsum(x: Tensor, out: Tensor, stream: Stream, *, exclusive: bool) -> None:
    """Queue the running sum of the vector `x` into `out` on `stream`: the device scan in one pass over the elements,
    the sum of those before each one when `exclusive`. The operands are kept until it completes."""
    api = library()
    assert api is not None
    scan = api.exclusive_scan if exclusive else api.inclusive_scan
    held = Array(x)
    scan(
        d_in=held,
        d_out=Array(out),
        op=api.OpKind.PLUS,
        init_value=_zero(held.dtype),
        num_items=held.size,
        stream=Queue(stream),
    )
    stream.keep(x, out)
