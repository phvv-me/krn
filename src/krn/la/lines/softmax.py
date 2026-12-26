from ... import Matrix, kernel, struct
from ... import types as T
from .partials import Plan, exponentials_about


@struct
class Softmax:
    """The sum of exp(x - max), which a softmax divides by and a log softmax takes the log of.

    The line's chunks keep their online maximum and sum of exponentials."""

    @kernel
    def chunks(self, parts: Matrix[T.f32], row: T.Integer, middle: T.f32, plan: Plan, sums: tuple[T.f32, ...]) -> T.f32:
        return exponentials_about(parts, row, middle, plan)
