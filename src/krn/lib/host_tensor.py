from typing import Self

from .. import types as T
from .._devices.allocation import Allocation
from ..frontend.ein import Op
from ..frontend.tensor import Reduction, Tensor
from ..frontend.tile import Rank
from ..layout import Layout, layout_of
from ..runtime.cuda_launch import LaunchTensor
from ..runtime.permission import Permission
from ..runtime.storage import TensorStorage
from ..types.numbers.integer import u1
from .held import held
from .tensor_copy import dense_copy
from .tensor_ein import ein
from .tensor_elementwise import elementwise_methods
from .tensor_reduce import axis_index, reduce
from .tensor_scan import along_rows, masked_cumsum_middle, own_scan, row_scan, running, scanned, softmax

_held_scan = held(scanned)  # `scanned` stays a General for its `.on` bodies, and the methods call it held


class HostTensor[E: T.Scalar, R: Rank = Rank, S: TensorStorage = TensorStorage](LaunchTensor, Tensor[E, R]):
    """The base of the backends' tensor classes, whose docstrings are the frontend `Tensor`'s and `LaunchTensor`'s.
    `_storage` is the record every view of the tensor shares, of the backend's own kind `S`."""

    _storage: S

    @property
    def allocation(self) -> Allocation:
        """Who allocated these bytes, which pool owns them, and the exporter for an import."""
        return self._storage.allocation

    @property
    def _storage_id(self) -> int:
        return id(self._storage)

    @property
    def layout(self) -> Layout:
        return layout_of(self)

    @property
    def nbytes(self) -> int:
        """The bytes of storage the view reaches, which is what a copy must cover."""
        return self._view.span_bytes

    @property
    def permission(self) -> Permission:
        """What a kernel may do with this memory, from the record its import or its allocation made."""
        return self._storage.permission

    @property
    def strides(self) -> tuple[int, ...]:
        return self._view.byte_strides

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
    ) -> Tensor[E | D]:
        """Along the rows of a matrix or along a vector, one scan takes every option. Along another axis each option is
        a scan of its own, so the options are not combined there."""
        axis = axis_index(axis, len(self.shape))
        if where is None:
            if dtype is None or dtype == self.dtype:  # the held scan, positionally: a held call matches keywords apart
                return _held_scan(self, axis, False, exclusive, reverse)
            return own_scan(self, axis, dtype, exclusive=exclusive, reverse=reverse)
        if where.shape != self.shape:
            raise ValueError(f"cumsum mask shape {where.shape} differs from input shape {self.shape}")
        if where.dtype is not u1:
            raise TypeError(f"cumsum needs a boolean mask, got {where.dtype}")
        result = self.dtype if dtype is None else dtype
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
