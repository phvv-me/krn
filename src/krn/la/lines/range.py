"""The chunk form of `math.ptp`."""

from ... import kernel, struct
from .partials import highest, lowest


@struct
class Range:
    """The largest value of a line less its smallest."""

    @kernel
    def chunks(self, parts, row, middle, plan):
        return highest(parts, row, plan) - lowest(parts, row, plan)
