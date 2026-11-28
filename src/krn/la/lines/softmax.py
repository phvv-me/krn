"""The chunk form of `math.softmax`."""

from ... import kernel, struct
from .partials import exponentials_about


@struct
class Softmax:
    """exp(x - max) over its sum: the line's chunks keep their online maximum and sum of exponentials."""

    @kernel
    def chunks(self, parts, row, middle, plan):
        return exponentials_about(parts, row, middle, plan)
