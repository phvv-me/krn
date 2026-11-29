from ... import Const, struct


@struct
class Window:
    """Where tap `f` of an output position `o` reads along depth, height and width."""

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


@struct
class Tiling:
    """The output tile one block of the general kernel computes, `filters` by `columns` of one output row, and the
    channels one product step reads."""

    filters: Const[int] = 64
    columns: Const[int] = 64
    step: Const[int] = 16
