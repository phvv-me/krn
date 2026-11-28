"""`Conv`, a convolution's arguments, applied by calling it on the input and the weights."""

from ... import Tensor
from ... import types as T
from ..._internals.dataclass import value
from .call import Call

type Axes = int | tuple[int, ...]


@value
class Conv:
    """A convolution of rank 1 to 3 in PyTorch's layout and arguments, applied by calling it on `(x, w)`.

    stride, padding, dilation: an int, or one per spatial axis.
    groups: channel groups; one a channel, with one filter each, is depthwise.
    transposed: a transposed convolution, `w` laid out (in channels, out channels / groups, *kernel).
    """

    stride: Axes = 1
    padding: Axes = 0
    dilation: Axes = 1
    groups: int = 1
    transposed: bool = False

    def __call__[E: T.fp](self, x: Tensor[E], w: Tensor[E]) -> Tensor[E]:
        """The convolution of `x` (images, channels, *spatial) by `w` (filters, channels / groups, *kernel)."""
        return Call(conv=self, x=x, w=w).run()
