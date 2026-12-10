from ... import struct


@struct
class TileShape:
    """The values a block's tile holds, the values each thread takes, the fewest threads a block has, the most a tile
    of several lines has and the most a tile of one line has, the longest line a tile pads to a power of two, the
    multiple a longer line pads to, and the widest tile, past which a line goes to the chunked path."""

    values: int
    per_thread: int
    fewest: int
    most_shared: int
    most_single: int
    longest: int
    step: int
    widest: int
