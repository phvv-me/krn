from typing import Self, cast

import numpy as np

from .. import types as T
from .._devices.allocation import Allocation
from .._internals.layout import ViewDescriptor
from ..compiler.dtypes import Dtype, folded, from_sketch, to_sketch
from ..frontend.ein import Op
from ..frontend.tensor import Reduction, Tensor
from ..frontend.tile import Rank
from ..layout import Layout, layout_of
from ..runtime.api import Device
from ..runtime.arguments import card_types
from ..runtime.launch_arguments import LaunchTensor
from ..runtime.storage import TensorStorage
from ..types.numbers.integer import u1
from .held import held
from .tensor_copy import dense_copy
from .tensor_ein import ein
from .tensor_elementwise import elementwise_methods
from .tensor_reduce import axis_index, reduce
from .tensor_scan import along_rows, masked_cumsum_middle, own_scan, row_scan, running, scanned, softmax

_held_scan = held(scanned)


class HostTensor[E: T.Scalar, R: Rank = Rank, S: TensorStorage = TensorStorage, Owner: Device = Device](
    LaunchTensor[S], Tensor[E, R]
):
    """Memory of an `Owner` with its element type and the view that addresses it, in bytes.

    The base of the backends' tensor classes, whose docstrings are the frontend `Tensor`'s and `LaunchTensor`'s."""

    @property
    def _reached(self) -> int:
        """The address of the lowest byte this view reaches."""
        return self.pointer + self._view.start

    @property
    def _storage_id(self) -> int:
        return id(self._storage)

    @property
    def allocation(self) -> Allocation:
        """Who allocated these bytes, which pool owns them, and the exporter for an import."""
        return self._storage.allocation

    @property
    def device(self) -> Owner:
        """The device whose memory this is."""
        return self._device

    @property
    def layout(self) -> Layout:
        return layout_of(self)

    @property
    def nbytes(self) -> int:
        """The bytes of storage the view reaches, which is what a copy must cover."""
        return self._view.span_bytes

    @property
    def strides(self) -> tuple[int, ...]:
        return self._view.byte_strides

    def __init__(
        self,
        device: Owner,
        storage: S,
        dtype: type[T.Scalar],
        view: ViewDescriptor,
        types: tuple[Dtype, np.dtype] | None = None,
    ) -> None:
        """types: the card types of `dtype` (`card_types`) where the caller knows them. A held call makes the same views
        and allocations at every call."""
        self._device, self._storage, self.shape, self._view = device, storage, view.shape, view
        self.dtype = cast("type[E]", dtype)
        self._element, self._host_dtype = card_types(dtype) if types is None else types

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._host_dtype}{list(self.shape)} at {self.pointer:#x})"

    def _alias(self, view: ViewDescriptor) -> Self:
        return type(self)(self._device, self._storage, self.dtype, view, (self._element, self._host_dtype))

    def _over(self, span: np.ndarray) -> np.ndarray:
        """The array in `span`, a host copy of the bytes the view reaches, in the view's strides."""
        offset = self._view.byte_offset - self._view.start
        return np.ndarray(self.shape, self._host_dtype, buffer=span, offset=offset, strides=self.strides)

    def _reduce(self, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
        return reduce(self, op, axis, keepdims)

    def _reshape(self, shape: tuple[int, ...]) -> Self:
        return self._alias(self._view.reshape(shape))

    def copy(self) -> Tensor[E]:
        """A dense copy in new memory of the device, made by the copy kernel, so the copy owns its bytes."""
        return dense_copy(self)

    def cumprod(self, axis: int = -1) -> Tensor[E]:
        return _held_scan(self, axis_index(axis, len(self.shape)), product=True, exclusive=False, reverse=False)

    def cumsum[D: T.Scalar](
        self,
        axis: int = -1,
        *,
        exclusive: bool = False,
        reverse: bool = False,
        where: Tensor[u1] | None = None,
        dtype: type[D] | None = None,
    ) -> Tensor:
        """Along the rows of a matrix or along a vector, one scan takes every option. Along another axis each option is
        a scan of its own, so the options are not combined there."""
        axis = axis_index(axis, len(self.shape))
        own = to_sketch(folded(from_sketch(self.dtype))[1])
        result = own if dtype is None else dtype
        if where is None:
            if result == own:
                return _held_scan(self, axis, False, exclusive, reverse)
            return own_scan(self, axis, result, exclusive=exclusive, reverse=reverse)
        if where.shape != self.shape:
            raise ValueError(f"cumsum mask shape {where.shape} differs from input shape {self.shape}")
        if where.dtype is not u1:
            raise TypeError(f"cumsum needs a boolean mask, got {where.dtype}")
        if along_rows(self, axis):
            return row_scan(self, result, exclusive=exclusive, reverse=reverse, keep=where)
        if exclusive or reverse:
            raise TypeError(
                "a masked cumsum takes no exclusive or reverse option along an axis that is not the last of a matrix "
                "or a vector: mask the source or scan unmasked"
            )
        return running(self, axis, masked_cumsum_middle, result, where)

    def ein(self, expr: str, *others: Tensor, op: Op | None = None) -> Tensor[E]:
        return ein(self, expr, others, op)

    def softmax(self, axis: int = -1) -> Tensor[E]:
        return softmax(self, axis)

    def transpose(self, *axes: int) -> Self:
        return self._alias(self._view.transpose(axes or None))


for _name, _method in elementwise_methods().items():
    setattr(HostTensor, _name, _method)
