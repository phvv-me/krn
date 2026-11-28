"""The chunk form of `normalize`'s `unit`."""

from ... import kernel, struct


@struct
class Unit:
    """No scale: each moved value is kept as it is."""

    @kernel
    def chunks(self, parts, row, middle, plan):
        return 1.0
