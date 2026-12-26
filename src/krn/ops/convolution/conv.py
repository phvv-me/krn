from ... import Tensor
from ... import types as T
from ..._internals.dataclass import value
from ..held import held
from .call import Call

type Axes = int | tuple[int, ...]


@value
class Conv:
    """Grouped forward or transposed convolution over one to three spatial axes in PyTorch's tensor layout."""

    stride: Axes = 1
    padding: Axes = 0
    dilation: Axes = 1
    groups: int = 1
    transposed: bool = False
    output_padding: Axes = 0

    def __call__[E: T.fp](self, x: Tensor[E], w: Tensor[E]) -> Tensor[E]:
        """The convolution of `x` (images, channels, *spatial) by `w` (filters, channels / groups, *kernel)."""
        return _convolved(self, x, w)


@held
def _convolved[E: T.fp](conv: Conv, x: Tensor[E], w: Tensor[E]) -> Tensor[E]:
    """The convolution `conv` of `x` by `w`, held for its repeats: a later call of the same views replays the
    allocation of the output and the held launch of the body that took the call (`krn.ops.held`)."""
    return Call(conv=conv, x=x, w=w).run()
