from ... import struct


@struct
class Window:
    """Where tap `f` of an output position `o` reads along depth, height and width."""

    scale_d: int
    scale_h: int
    scale_w: int
    offset_d: int
    offset_h: int
    offset_w: int
    dilation_d: int
    dilation_h: int
    dilation_w: int
    flip: int
