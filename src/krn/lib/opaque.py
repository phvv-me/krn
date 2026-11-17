"""Refusals for a request to check inside a vendor matrix product, whose intermediate states the vendor does not expose.

A vendor GEMM is one semantic operation: krn sees its operands and its output, and nothing between them. An arithmetic
request names fields the matrix-unit route does not state (the rounding of each product, the accumulator of one
instruction), so it is refused with the compute that runs the product. A finite output is evidence about the exposed
values only, never proof about the products and partial sums inside the instruction.

A field the entry leaves `None` is unstated by the vendor. The call sets it (the cuBLASLt compute type and the mma.sync
accumulator type give `accumulate`), so the call's own record fills it before the comparison. A field still unstated
after filling is refused as unstated, and a field the call states differently is refused as different.
"""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from krn.compiler.arithmetic_spec import CONTRACTION, ArithmeticSpec, Family
from krn.errors import TargetError
from krn.facts.opacity import OpaqueBehavior
from krn.facts.targets import Target

_INSIDE = ("family", "accumulate", "contraction", "reduction_order", "fast_accumulation")
_STATED: Final[Mapping[str, ArithmeticSpec]] = MappingProxyType(
    {
        entry: ArithmeticSpec(family=Family.MATRIX, contraction=CONTRACTION["matrix unit"])
        for entry in ("mma.sync f16 and bf16", "Apple simdgroup_matrix")
    }
)
"""The inside-the-instruction fields each matrix-unit entry states. The contraction is the instruction's own, and the
accumulator and the reduction order are left unstated for the call to fill."""


def internal_refusal(
    request: ArithmeticSpec, entry: OpaqueBehavior, target: Target, configured: ArithmeticSpec
) -> TargetError | None:
    """The refusal for a request whose inside-the-instruction fields the matrix-unit route of `entry` does not confirm.

    `configured` is the record the call itself realizes, which supplies each field the entry leaves unstated. Operands,
    output and scaling sit on the exposed boundary, and split-K partial storage, the algorithm and the environment
    belong to the route, so the dispatcher's route check decides them and they are never refused here.
    """
    stated = _filled(_STATED[entry.name], configured)
    inside = ArithmeticSpec(
        family=request.family,
        accumulate=request.accumulate,
        contraction=request.contraction,
        reduction_order=request.reduction_order,
        fast_accumulation=request.fast_accumulation,
    )
    if not (violated := inside.violated_by(stated)):
        return None
    requested = ", ".join(f"{field}={getattr(request, field)}" for field in violated)
    reasons = "; ".join(_reason(field, getattr(stated, field)) for field in violated)
    return TargetError(
        f"matrix product {requested}",
        target.arch,
        f"{entry.name} runs inside one vendor instruction: {entry.documented}; {reasons}",
        "drop the fields the vendor does not state to accept its arithmetic, or compute the product in a krn kernel "
        "whose sums name every field",
    )


def _filled(stated: ArithmeticSpec, configured: ArithmeticSpec) -> ArithmeticSpec:
    """The entry's record with each field it leaves unstated taken from the call's own record."""
    return replace(stated, **{field: getattr(configured, field) for field in _INSIDE if getattr(stated, field) is None})


def _reason(field: str, stated: str | bool | None) -> str:
    """Why one requested field is refused: the route does not state it, or states a different value."""
    if stated is None:
        return f"the call leaves {field} unstated, so the route cannot confirm it"
    return f"the route states {field}={stated}, not the requested value"
