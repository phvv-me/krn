from ._base import i32, operation


@operation
def hadd(x: i32, y: i32) -> i32:
    """The average of x and y rounded down, without overflow: (x & y) + ((x ^ y) >> 1), as CUDA's __hadd."""
    return (x & y) + ((x ^ y) >> 1)
