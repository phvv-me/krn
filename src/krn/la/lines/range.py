from ... import Matrix, kernel, struct
from ... import types as T
from .partials import Plan


@struct
class Range:
    """The largest value of a line less its smallest."""

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> T.f32:
        _, _, _, top, low, _ = sums
        return top - low
