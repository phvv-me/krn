from ... import kernel, struct


@struct
class Unit:
    """No scale: each moved value is kept as it is."""

    @kernel
    def chunks(self, parts, row, middle, plan, sums):
        return 1.0
