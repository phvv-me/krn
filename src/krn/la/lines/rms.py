"""The chunk form of `math.rms`."""

from ... import Const, kernel, math, struct
from .partials import squares_about


@struct
class Rms:
    """The root mean square of the distances from the center, `eps` added under the root."""

    eps: Const[float] = 0.0

    @kernel
    def chunks(self, parts, row, middle, plan):
        return math.sqrt(squares_about(parts, row, middle, plan) / plan.length + self.eps)
