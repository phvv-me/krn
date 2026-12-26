from collections.abc import Sequence

from ....compiler.dtypes import BF16, F16, Dtype, Kind
from ....errors import Span, TargetError
from .family import Family
from .llvm_type import TARGET, ScalarType
from .math_functions import HEADER_PREFIX, MUL_HIGH, NO_LOWERING, MathFunctions
from .operand import Operand

HEADER_SYMBOL = "krn_h"
OPERAND, RESULT = "krn.wide.operand", "krn.wide.result"


class NamedMath(Family):
    """Prints the functions a target names itself: the high half of a product, a vendor header's function, `ldexp` and
    the `fma` of a half."""

    names = frozenset({"header", "ldexp", "fma", *MUL_HIGH})

    def _header(self, name: str, llvm_type: str, operand: str) -> str:
        """The function a vendor header names last in `name`, of one `llvm_type` value, which goes to its symbol and
        comes back by a pointer."""
        function = self.function
        function.local(OPERAND, llvm_type)
        function.local(RESULT, llvm_type)
        function.store(OPERAND, operand)
        pointer, symbol = function.dialect.stack_pointer(llvm_type), f"{HEADER_SYMBOL}{name.rpartition('.')[2]}"
        function.invoke(symbol, "void", ((pointer, function.slot(OPERAND)), (pointer, function.slot(RESULT))))
        return function.load(RESULT)

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        llvm_type, texts = ScalarType.of(dtype, span), tuple(operand.text for operand in operands)
        if name in MUL_HIGH:
            return self.function.call(name, llvm_type, texts)
        if name.startswith(HEADER_PREFIX):
            return self._header(name, llvm_type, texts[0])
        if name == "fma" and dtype in (F16, BF16):
            return MathFunctions(self.function).fma(dtype, texts)
        if name == "ldexp" and dtype.kind is Kind.FLOAT:
            x, exponent = texts
            symbol = self.function.dialect.libm(name, dtype.bits)
            return self.function.invoke(symbol, llvm_type, ((llvm_type, x), ("i32", exponent)))
        raise TargetError(
            f"the {name} function on {dtype} scalars",
            TARGET,
            NO_LOWERING,
            "call it on a float operand, or use another function this target prints",
            span=span,
        )
