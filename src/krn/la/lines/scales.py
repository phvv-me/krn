from ... import Matrix, kernel, math, struct
from ... import types as T
from .partials import Plan, exponentials_about, magnitudes_about, squares_about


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


@struct
class Range:
    """The largest value of a line less its smallest."""

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> T.f32:
        _, _, _, top, low, _ = sums
        return top - low


@struct
class Softmax:
    """The sum of exp(x - max), which a softmax divides by and a log softmax takes the log of.

    The line's chunks keep their online maximum and sum of exponentials."""

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> T.f32:
        return exponentials_about(parts, row, middle, plan)


@struct
class Unit:
    """No scale: each moved value is kept as it is."""

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> float:
        return 1.0


type Scale = Unit | Norm | Range | Softmax
