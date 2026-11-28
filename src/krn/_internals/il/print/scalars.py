"""Today's scalar printer, taking its operands from the legal IL.

A primitive the old printer spells by name (a bit operation, a packed or saturating function, a table read, a
coordinate, a fence, a libm or fast row) is read there from an `Intrinsic` expression whose arguments are expressions.
The legal IL's arguments are values the printer has printed already, so each is held under the name of a `Var` of its
dtype, which `value` reads as that text, and an argument that is a known constant stays a `Const`, since the old code
reads a table, a mask or a width from the literal itself. The primitive is then spelled by the very code the old path
runs: a name that code spells is never refused here, and one it does not spell is refused as it is there."""

from ....compiler.dtypes import Dtype
from ....compiler.ir import Const, Expr, Intrinsic, Var
from ....errors import Span
from ....facts.targets import Target
from ...nvvm.asynchrony import TRANSACTION_PREFIXES
from ...nvvm.atomics import SCOPED_PREFIXES
from ...nvvm.function import Function
from ...nvvm.scalars import Scalars
from ...nvvm.shared_arrays import SharedArrays
from .operand import Operand

HELD = "krn.operand"  # the prefix of the name a held operand answers to, whose dot no user name can carry
# the primitives whose first operand the old printer reads as the memory element a `Load` names, not as a value
ELEMENT_PREFIXES = (*SCOPED_PREFIXES, "cache.", "async_copy.", *TRANSACTION_PREFIXES, "dsmem.")


class LegalScalars(Scalars):
    """The scalar printer, which also reads a `Var` that `spell` holds as the operand it names."""

    def __init__(self, function: Function, target: Target, lanes: int, shared: SharedArrays | None = None) -> None:
        super().__init__(function, target, lanes, None, shared)
        self._held: dict[str, str] = {}

    def value(self, expr: Expr) -> str:
        if isinstance(expr, Var) and expr.name in self._held:
            return self._held[expr.name]
        return super().value(expr)

    def spell(
        self,
        name: str,
        dtype: Dtype,
        operands: tuple[Operand, ...],
        constants: tuple[int | float | None, ...],
        span: Span,
    ) -> str:
        """The text of the primitive `name` of the result dtype `dtype` over `operands`, as the old path spells it.
        `constants` holds the value of each operand that is a known constant, and None for the others."""
        arguments: list[Expr] = []
        for position, (operand, constant) in enumerate(zip(operands, constants, strict=True)):
            if constant is not None:
                arguments.append(Const(type=operand.dtype, value=constant, span=span))
                continue
            held = f"{HELD}.{position}"
            self._held[held] = operand.text
            arguments.append(Var(type=operand.dtype, name=held, span=span))
        return self.value(Intrinsic(type=dtype, name=name, args=tuple(arguments), span=span))
