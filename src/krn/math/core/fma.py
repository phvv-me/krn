from ..._internals.forms import Fused
from ..._internals.operation import FLOAT32_64, Services, at_least, compose, missing, operation
from ...compiler.dtypes import BF16, F16
from ...compiler.ir import Expr, Fn, Intrinsic, Math
from ...errors import Span
from ...facts.targets import CPU, NV, Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types.numbers.scalar import Scalar
from ._lanes import _lanes
from ._operand_sets import Shape


def _fma(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.FMA, operands, span=span)


def _fma_half(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """A half-precision fused multiply-add: the native instruction, which rounds once."""
    return Intrinsic(_lanes(operands[0].dtype, shape), "fma", operands, span=span)


@Fused
@missing(
    instead="fma takes f32 or f64, and a half type where the target has a fused instruction for it: convert the "
    "operands with .to(T.f32)"
)
@compose(_fma_half, NV, Apple, operands=frozenset({F16}))
@compose(_fma_half, NV, minimum=at_least(NV, "sm_80"), operands=frozenset({BF16}))
@compose(_fma, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def fma[T: Scalar](
    a: T | Tile[T] | Tensor[T],
    b: T | float | Tile[T] | Tensor[T],
    c: T | float | Tile[T] | Tensor[T],
) -> T | Tile[T] | Tensor[T]:
    """`a * b + c` with one rounding, in the type of the operands (`fma.rn.f32`, `v_fma_f32`, `fma`).

    More operands are pairs, a multiplier and a term, each one more fused step on the result so far, in the
    order written: `fma(c3, x, c2, x, c1, x, c0)` is Horner's rule with one rounding a step, and its factors
    need not be one value."""
    intercepted_by_capture("math.fma")
