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
