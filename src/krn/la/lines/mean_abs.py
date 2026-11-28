"""The chunk form of `math.mean_abs`."""

from ... import kernel, struct
from .partials import magnitudes_about


@struct
class MeanAbs:
    """The mean magnitude of the distances from the center."""

    @kernel
    def chunks(self, parts, row, middle, plan):
        return magnitudes_about(parts, row, middle, plan) / plan.length
