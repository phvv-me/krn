"""Small operations that exercise the operation core's abilities for the group migration: a per-target default for a
parameter a printed row takes (`wrap_by_lanes`), a builder that decides what an omitted argument means
(`scale_or_double`), a bounded loop and a while loop in a plain body (`halve_sixteen`), and a printed name whose effects
the operation declares (`join_lanes`)."""

from krn import math
from krn import types as T
from krn._internals.operation import Services, compose_aligned, declaration, defaults, missing, native, operation
from krn.compiler.dtypes import F32
from krn.compiler.ir import Const, Expr, Op
from krn.errors import Span
from krn.facts.targets import NV, Apple, Target


@defaults(divisor=lambda target: float(target.warp_size))
@native(NV, Apple, nvvm={(F32, F32): "libm.fmod"}, air={(F32, F32): "libm.fmod"})
@operation
def wrap_by_lanes(x: T.f32, *, divisor: T.f32 | None = None) -> T.f32:
    return x - math.floor(x / divisor) * divisor


def _scale(lower: Services, operands: tuple[Expr | None, ...], shape: tuple[int, ...] | None, span: Span) -> Expr:
    match operands:
        case (Expr() as x, Expr() as factor):
            return lower.binary(Op.MUL, x, factor)
        case (Expr() as x, None):
            return lower.binary(Op.MUL, x, Const(F32, 2.0, span=span))
    raise ValueError("scale_or_double takes one operand, and an optional factor")


@missing(instead="scale_or_double takes an f32 operand: convert the operand with .to(T.f32)")
@compose_aligned(_scale, Target, operands=frozenset({F32}))
@declaration
def scale_or_double(x: T.f32, *, factor: T.f32 | None = None) -> T.f32:
    raise NotImplementedError("the aligned row builds the expression")


@operation
def halve_sixteen(x: T.f32) -> T.f32:
    total = x
    for _ in range(2):
        total = total * 0.5
    count = 0
    while count < 2:
        total = total * 0.5
        count += 1
    return total


@missing(instead="join_lanes takes an f32 operand: convert the operand with .to(T.f32)")
@native(NV, Apple, nvvm={F32: "block.test_join"}, air={F32: "block.test_join"}, collective=True, impure=True)
@declaration
def join_lanes(x: T.f32) -> T.f32:
    raise NotImplementedError("the printed name runs through its name")


@defaults(scale=lambda target: 2.0)
@operation
def scale_by_default(x: T.f32, *, scale: T.f32 | None = None) -> T.f32:
    return x * scale
