from ... import kernel, struct
from .partials import magnitudes_about


@struct
class MeanAbs:
    """The mean magnitude of the distances from the center."""

    @kernel
    def chunks(self, parts, row, middle, plan, sums):
        return magnitudes_about(sums, middle, plan) / plan.length
