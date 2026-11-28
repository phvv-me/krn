"""The chunk form of `la.norm`."""

from ... import Const, kernel, math, struct
from .partials import highest, lowest, magnitudes_about, squares_about


@struct
class Norm:
    """The vector norm of the distances from the center, of `ord` 1, 2 or infinity."""

    ord: Const[float] = 2.0

    @kernel
    def chunks(self, parts, row, middle, plan):
        if self.ord == 1:
            spread = magnitudes_about(parts, row, middle, plan)
        elif self.ord == 2:
            spread = math.sqrt(squares_about(parts, row, middle, plan))
        else:
            spread = max(highest(parts, row, plan) - middle, middle - lowest(parts, row, plan))
        return spread
