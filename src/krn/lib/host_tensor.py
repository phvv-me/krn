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
from .tensor_copy import dense_copy
from .tensor_ein import ein
from .tensor_elementwise import elementwise_methods
from .tensor_reduce import reduce
from .tensor_scan import (
    cumprod_middle,
    cumsum_middle,
    exclusive_cumsum_middle,
    masked_cumsum_middle,
    reverse_cumsum_middle,
    row_scan,
    running,
    softmax,
    vendor_scan,
)


class HostTensor[E: T.Scalar, R: Rank = Rank, S: TensorStorage = TensorStorage](LaunchTensor, Tensor[E, R]):
    """The base of the backends' tensor classes, whose docstrings are the frontend `Tensor`'s and `LaunchTensor`'s.
    `_storage` is the record every view of the tensor shares, of the backend's own kind `S`."""

    _storage: S

    @property
    def allocation(self) -> Allocation:
        """Who allocated these bytes, which pool owns them, and the exporter for an import."""
        return self._storage.allocation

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

    def copy(self) -> Tensor[E]:
        """A dense copy in new memory of the device, made by the copy kernel, so the copy owns its bytes."""
        return dense_copy(self)

    def cumprod(self, axis: int = -1) -> Tensor[E]:
        if (found := vendor_scan(self, axis, product=True)) is not None:
            return found
        if _along_rows(self, axis):
            return row_scan(self, self.dtype, product=True)
        return running(self, axis, cumprod_middle, self.dtype)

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
        result = self.dtype if dtype is None else dtype
        plain = where is None and result == self.dtype
        if plain and (found := vendor_scan(self, axis, exclusive=exclusive, reverse=reverse)) is not None:
            return found
        if _along_rows(self, axis):
            return row_scan(self, result, exclusive=exclusive, reverse=reverse, keep=where)
        if exclusive and reverse:
            raise TypeError(
                "an exclusive reverse cumsum is not built along an axis that is not the last of a matrix or a vector: "
                "take exclusive=True or reverse=True"
            )
        if where is not None and (exclusive or reverse):
            raise TypeError(
                "a masked cumsum takes no exclusive or reverse option along an axis that is not the last of a matrix "
                "or a vector: mask the source or scan unmasked"
            )
        if where is not None:
            return running(self, axis, masked_cumsum_middle, result, where)
        if reverse:
            return running(self, axis, reverse_cumsum_middle, result)
        return running(self, axis, exclusive_cumsum_middle if exclusive else cumsum_middle, result)

    def ein(self, expr: str, *others: Tensor, op: Op | None = None) -> Tensor[E]:
        return ein(self, expr, others, op)

    def softmax(self, axis: int = -1) -> Tensor[E]:
        return softmax(self, axis)


def _along_rows(source: Tensor, axis: int) -> bool:
    """Whether `axis` is the last one of a vector or a matrix, whose scan is the row scan."""
    rank = len(source.shape)
    return rank in (1, 2) and axis % rank == rank - 1


for _name, _method in elementwise_methods().items():
    setattr(HostTensor, _name, _method)
