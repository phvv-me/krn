from ... import struct


@struct
class TileShape:
    """The values a tile of several lines holds, the values each thread takes, the fewest and the most threads a block
    has, the longest line a tile pads to a power of two, the multiple a longer line pads to, and the widest tile, past
    which a line goes to the chunked path."""

    values: int
    per_thread: int
    fewest: int
    most: int
    longest: int
    step: int
    widest: int
