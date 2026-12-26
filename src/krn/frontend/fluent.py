from typing import TYPE_CHECKING, Self

from ..types.method import Method
from ..types.numbers.floating import fp
from ..types.numbers.scalar import Scalar
from .declarations import intercepted_by_capture


class Fluent[E: Scalar]:
    """The functions of `krn.math` that a tile and a tensor have as methods: the compiler reads `x.exp()` as
    `math.exp(x)`, in the version `method` names. A tensor of a device runs its own on the host."""

    if TYPE_CHECKING:

        @property
        def dtype(self) -> type[E]: ...

    def _step[S: Fluent[fp]](self: S) -> S:
        intercepted_by_capture("a function of krn.math")

    def _versioned[S: Fluent[fp]](self: S, *, method: Method | None = None) -> S:
        intercepted_by_capture("a function of krn.math")

    def abs(self) -> Self:
        intercepted_by_capture("abs")

    def clip(self, low: Scalar | float, high: Scalar | float) -> Self:
        intercepted_by_capture("clip")

    ceil = floor = relu = round = round_away = trunc = _step

    cos = erf = exp = exp2 = expm1 = gelu = log = log10 = log1p = log2 = _versioned

    rsqrt = sigmoid = silu = sin = softplus = sqrt = tanh = _versioned
