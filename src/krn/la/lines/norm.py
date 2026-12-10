from ... import kernel, math, struct
from .partials import magnitudes_about, squares_about


@struct
class Norm:
    """The vector norm of the distances from the center, of `ord` 1, 2 or infinity."""

    ord: float = 2.0

    @kernel
    def chunks(self, parts, row, middle, plan, sums):
        _, _, _, top, low, _ = sums
        if self.ord == 1:
            spread = magnitudes_about(sums, middle, plan)
        elif self.ord == 2:
            spread = math.sqrt(squares_about(sums, middle, plan))
        else:
            spread = max(top - middle, middle - low)
        return spread
