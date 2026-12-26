from ... import Matrix, kernel, math, struct
from ... import types as T
from .partials import Plan, magnitudes_about, squares_about


@struct
class Norm:
    """The vector norm of the distances from the center, of `ord` 1, 2 or infinity.

    With `mean` the magnitudes or squares are averaged, and `eps` is added under the root: the mean magnitude and the
    root mean square."""

    ord: float = 2.0
    mean: bool = False
    eps: float = 0.0

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> T.f32:
        _, _, _, top, low, _ = sums
        share = 1.0 / plan.length if self.mean else 1.0
        if self.ord == 1:
            spread = magnitudes_about(sums, middle, plan) * share
        elif self.ord == 2:
            spread = math.sqrt(squares_about(sums, middle, plan) * share + self.eps)
        else:
            spread = max(top - middle, middle - low)
        return spread
