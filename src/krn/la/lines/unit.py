from ... import Matrix, kernel, struct
from ... import types as T
from .partials import Plan


@struct
class Unit:
    """No scale: each moved value is kept as it is."""

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> float:
        return 1.0
