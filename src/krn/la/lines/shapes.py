from ... import Const, struct


@struct
class TileShape:
    """The values a block's tile holds, the values each thread takes, the fewest threads a block has, and the most a
    tile of several lines has."""

    values: Const[int]
    per_thread: Const[int]
    fewest: Const[int]
    most_shared: Const[int]
