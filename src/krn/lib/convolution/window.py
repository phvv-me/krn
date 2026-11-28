"""Where the taps of an output position read, passed to the convolution kernels by value."""

from ... import Const, struct


@struct
class Window:
    """Where tap `f` of an output position `o` reads along depth, height and width.

    The input index is `o * scale + offset + f * dilation`, and the weight's tap is `f`, or `k - 1 - f` when `flip` is
    1. The fields are constants of the specialization, one per convolution geometry, so the kernel folds them.
    """

    scale_d: Const[int]
    scale_h: Const[int]
    scale_w: Const[int]
    offset_d: Const[int]
    offset_h: Const[int]
    offset_w: Const[int]
    dilation_d: Const[int]
    dilation_h: Const[int]
    dilation_w: Const[int]
    flip: Const[int]
