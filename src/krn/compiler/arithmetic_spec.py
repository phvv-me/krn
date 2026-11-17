"""The arithmetic an operation requests or realizes, one record shape for every family.

A request sets the fields its caller cares about and leaves the rest `None`; an effective record sets the fields its
route states and leaves the rest `None` (unknown). `violated_by` names every field a request sets that the record does
not confirm, so an explicit requirement is refused when the route differs or does not say.

Fields each family carries (x = carried):

    field              POINTWISE  REDUCTION  DOT  MATRIX
    storage                x        x                 x
    product_input                             x      x
    accumulate                      x         x      x
    contraction            x        x         x      x
    reduction_order                 x         x      x
    partial_storage                                  x
    fast_accumulation                                x
    scaling                                          x
    output                 x        x         x      x

Today the compiler realizes POINTWISE with the strict flags (no fusion), REDUCTION with f32 accumulation for floats of
at most 32 bits (the element type for integers) and the routine's own order (the lane tree the Metal reduction
computes), DOT with the product operands' types, and MATRIX through the library's routine.
"""

from collections.abc import Mapping
from dataclasses import fields
from enum import StrEnum, auto
from types import MappingProxyType
from typing import Final

from krn._internals.dataclass import value
from krn.facts.targets import Feature, Target

from .contract import Contraction, ReductionOrder
from .dtypes import Dtype
from .ir import Accumulate, Cast, Kernel, Reduce
from .numerics import expressions
from .validity import walk


class Family(StrEnum):
    POINTWISE = auto()
    REDUCTION = auto()
    DOT = auto()
    MATRIX = auto()


class Format(StrEnum):
    """The float formats a spec may name: `krn.types.name_of` spells all of them but TF32, which the compiler's
    `Dtype` lacks."""

    F64 = auto()
    F32 = auto()
    TF32 = auto()
    BF16 = auto()
    F16 = auto()
    F8E5M2 = auto()
    F8E4M3FN = auto()
    F8E5M2FNUZ = auto()
    F8E4M3FNUZ = auto()
    F6E3M2 = auto()
    F6E2M3 = auto()
    F4E2M1 = auto()


CONTRACTION: Final[Mapping[str, Contraction]] = MappingProxyType(
    {
        "separate multiply and add": Contraction.NONE,
        "explicit fma": Contraction.FUSED,
        "accumulate scalar fallback": Contraction.FUSED,
        "matrix unit": Contraction.UNSPECIFIED,
    }
)
"""The effective contraction of each route that multiplies and adds. A separate multiply and add rounds twice, while
`math.fma` and `.fma()` round once and the scalar fallback of an `Accumulate` fuses each product. A matrix unit's own
instruction decides its rounding, which no route promises."""


@value
class ArithmeticSpec:
    """A request or an effective record; `None` means unspecified in a request and unknown in a record. The last three
    fields describe the route of an effective record only: the routine that runs, the workspace ceiling its heuristic
    may use, and the environment variables that changed its arithmetic (an empty tuple when none was set)."""

    family: Family
    storage: Format | None = None
    product_input: Format | None = None
    accumulate: Format | None = None
    contraction: Contraction | None = None
    reduction_order: ReductionOrder | None = None
    partial_storage: Format | None = None
    fast_accumulation: bool | None = None
    scaling: Format | None = None
    output: Format | None = None
    algorithm: str | None = None
    workspace_bytes: int | None = None
    environment: tuple[tuple[str, str], ...] | None = None

    def violated_by(self, effective: ArithmeticSpec) -> tuple[str, ...]:
        """The fields this request sets that `effective` does not confirm: a different value, or an unknown one."""
        return tuple(
            field.name
            for field in fields(self)
            if (wanted := getattr(self, field.name)) is not None and getattr(effective, field.name) != wanted
        )

    def describe(self) -> str:
        """One decision line: the family, then the input, accumulator, output, order and contraction the record sets."""
        parts = (
            ("input", self.storage or self.product_input),
            ("accumulate", self.accumulate),
            ("output", self.output),
            ("order", self.reduction_order),
            ("contraction", self.contraction),
        )
        return f"{self.family}: " + ", ".join(f"{label} {value}" for label, value in parts if value is not None)


def native_policy(kernel: Kernel, target: Target) -> tuple[ArithmeticSpec, ...]:
    """One record per reduction and matrix product of `kernel`, as the native path realizes it: a reduction reads its
    operand's storage format, converts it to its accumulator (f32 for floats of at most 32 bits unless `acc=` says
    otherwise) and takes the routine's order; a matrix product accumulates in f32 and fuses by the route the target
    computes it with."""
    route = "matrix unit" if target.has(Feature.TENSOR_CORE) else "accumulate scalar fallback"
    reductions = (_reduction(found) for found in expressions(kernel) if isinstance(found, Reduce))
    products = (_product(statement, route) for statement in walk(kernel.body) if isinstance(statement, Accumulate))
    return (*reductions, *products)


def boundaries(kernel: Kernel, target: Target) -> tuple[str, ...]:
    """The accumulator, order and contraction boundaries of `kernel`, one line each: the accumulate formats, orders and
    contractions the native records realize, beside the order and contraction the contract requests."""
    records = native_policy(kernel, target)
    accumulators = sorted({str(record.accumulate or "integer") for record in records})
    orders = sorted({str(record.reduction_order) for record in records})
    contractions = sorted({str(record.contraction) for record in records})
    return (
        f"accumulator: {', '.join(accumulators) or 'none'}",
        f"order: {kernel.contract.reduction_order} requested, effective {', '.join(orders) or 'none'}",
        f"contraction: {kernel.contract.contraction} permitted, effective {', '.join(contractions) or 'none'}",
    )


def _format(dtype: Dtype) -> Format | None:
    """The float format of `dtype`; None for an integer, whose arithmetic is exact and has no rounding format."""
    return Format(str(dtype)) if dtype.is_float else None


def _reduction(e: Reduce) -> ArithmeticSpec:
    source = e.operand.operand if isinstance(e.operand, Cast) else e.operand
    return ArithmeticSpec(
        family=Family.REDUCTION,
        storage=_format(source.dtype),
        accumulate=_format(e.operand.dtype),
        contraction=CONTRACTION["separate multiply and add"],
        reduction_order=ReductionOrder.ROUTINE,
        output=_format(e.dtype),
    )


def _product(statement: Accumulate, route: str) -> ArithmeticSpec:
    return ArithmeticSpec(
        family=Family.MATRIX,
        product_input=_format(statement.lhs.dtype),
        accumulate=Format.F32,
        contraction=CONTRACTION[route],
        reduction_order=ReductionOrder.ROUTINE,
        output=_format(statement.acc.dtype),
    )
