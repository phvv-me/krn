from ._base import Integer, operation


@operation
def _absolute_difference[S: Integer](x: S, y: S) -> S:
    return x - y if x > y else y - x
