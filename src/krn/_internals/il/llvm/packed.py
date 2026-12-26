from collections.abc import Sequence

from ....compiler.dtypes import Dtype, Kind
from ....errors import Span, TargetError
from .family import Family
from .llvm_type import TARGET, ScalarType
from .operand import Operand

WORD = 32
EXTREMA = {"max": "gt", "min": "lt"}
SATURATING = {"saturating_add": "add", "saturating_sub": "sub"}
WRAPPING = {"vadd": "add", "vsub": "sub"}
DOTS = {"dp4a": (), "dp2a_lo": (("i1", "false"),), "dp2a_hi": (("i1", "true"),)}
OPEN = "the packed lane operation {name} has no lowering"


class Packed(Family):
    """Prints operations on the lanes of a 32-bit word as LLVM vector instructions: `simd.<operation><lanes>` for the
    operators of the language and `general.<function>.<sign><bits>x<lanes>` for the functions of `krn.simd`. The dot
    products of `krn.math` take whole words."""

    names = frozenset({"simd", "general"})

    def _emit(self, instruction: str) -> str:
        return self.function.compute(instruction)

    def _compared(self, relation: str, signed: bool, vector: str, x: str, y: str) -> str:
        """The lanes where `x` has `relation` to `y`, as a vector of i1."""
        predicate = relation if relation in ("eq", "ne") else f"{'s' if signed else 'u'}{relation}"
        return self._emit(f"icmp {predicate} {vector} {x}, {y}")

    def _picked(self, relation: str, signed: bool, lanes: int, vector: str, x: str, y: str) -> str:
        """Each lane of `x` that has `relation` to the lane of `y`, else the lane of `y`."""
        taken = self._compared(relation, signed, vector, x, y)
        return self._emit(f"select <{lanes} x i1> {taken}, {vector} {x}, {vector} {y}")

    def _widened(self, function: str, signed: bool, lanes: int, vector: str, x: str, y: str) -> str:
        """A saturating sum or difference, or an average rounded up, computed in lanes twice as wide."""
        width = WORD // lanes
        wide, extend = f"<{lanes} x i{2 * width}>", "sext" if signed else "zext"
        left, right = (self._emit(f"{extend} {vector} {lane} to {wide}") for lane in (x, y))
        if function == "avg":
            total = self._emit(f"add {wide} {left}, {right}")
            rounded = self._emit(f"add {wide} {total}, {_splat(1, lanes, 2 * width)}")
            result = self._emit(f"lshr {wide} {rounded}, {_splat(1, lanes, 2 * width)}")
        else:
            low, high = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if signed else (0, (1 << width) - 1)
            total = self._emit(f"{SATURATING[function]} {wide} {left}, {right}")
            capped = self._picked("lt", True, lanes, wide, total, _splat(high, lanes, 2 * width))
            result = self._picked("gt", True, lanes, wide, capped, _splat(low, lanes, 2 * width))
        return self._emit(f"trunc {wide} {result} to {vector}")

    def _dot(self, row: str, dtype: Dtype, words: list[tuple[str, str]]) -> str:
        """NVIDIA's accumulated dot product: `idp4a` sums 4 byte products, and `idp2a` 2 products of the halves of the
        first word with the low or the high bytes of the second."""
        sign = "s" if dtype.kind is Kind.SINT else "u"
        *factors, start = words
        return self.function.invoke(f"llvm.nvvm.i{row[:4]}.{sign}.{sign}", "i32", (*factors, *DOTS[row], start))

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        """The value of `dtype` that `name` computes from words or vectors of lanes."""
        family, _, row = name.partition(".")
        if row in DOTS:
            return self._dot(row, dtype, [operand.pair for operand in operands])
        function, _, packed = row.partition(".")
        lanes = int(name[-1])
        vector = f"<{lanes} x i{WORD // lanes}>"
        x, *rest = (self._emit(f"bitcast {operand.type} {operand.text} to {vector}") for operand in operands)
        if family == "simd":
            result = self._operator(function[:-1], lanes, vector, x, rest)
        else:
            result = self._function(function, packed.startswith("i"), lanes, vector, x, rest)
        if result is None:
            raise TargetError(name, TARGET, OPEN.format(name=name), "unpack the lanes and compute each", span=span)
        return self._emit(f"bitcast {vector} {result} to {ScalarType.of(dtype, span)}")

    def _operator(self, stem: str, lanes: int, vector: str, x: str, rest: list[str]) -> str | None:
        """A lane operator: `vcmp` sets every bit of a lane where the relation holds, and `vset` its lowest."""
        if stem == "vneg":
            return self._emit(f"sub {vector} zeroinitializer, {x}")
        if stem in WRAPPING:
            return self._emit(f"{WRAPPING[stem]} {vector} {x}, {rest[0]}")
        if not stem.startswith(("vcmp", "vset")):
            return None
        relation = stem[4:6]
        taken = self._compared(relation, stem.endswith("s"), vector, x, rest[0])
        return self._emit(f"{'sext' if stem.startswith('vcmp') else 'zext'} <{lanes} x i1> {taken} to {vector}")

    def _function(self, function: str, signed: bool, lanes: int, vector: str, x: str, rest: list[str]) -> str | None:
        """A function of `krn.simd` on each lane."""
        if function == "neg":
            return self._emit(f"sub {vector} zeroinitializer, {x}")
        if function in EXTREMA:
            return self._picked(EXTREMA[function], signed, lanes, vector, x, rest[0])
        if function == "abs_diff":
            larger, smaller = (
                self._picked(EXTREMA[each], signed, lanes, vector, x, rest[0]) for each in ("max", "min")
            )
            return self._emit(f"sub {vector} {larger}, {smaller}")
        if function in SATURATING or (function == "avg" and not signed):
            return self._widened(function, signed, lanes, vector, x, rest[0])
        return None


def _splat(value: int, lanes: int, bits: int) -> str:
    """The vector of `lanes` lanes that all hold `value`."""
    return f"<{', '.join([f'i{bits} {value}'] * lanes)}>"
