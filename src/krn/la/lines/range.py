from ... import kernel, struct


@struct
class Range:
    """The largest value of a line less its smallest."""

    @kernel
    def chunks(self, parts, row, middle, plan, sums):
        _, _, _, top, low, _ = sums
        return top - low
