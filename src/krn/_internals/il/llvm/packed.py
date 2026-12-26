from collections.abc import Sequence

from ....compiler.dtypes import Dtype, Kind
from ....errors import Span, TargetError
from .family import Family
from .llvm_type import TARGET, ScalarType
from .operand import Operand

PREFIX = "simd."
GENERAL = "general."
WORD = 32
LANE_OPS = (
    "vadd",
    "vsub",
    "vaddss",
    "vaddus",
    "vsubss",
    "vsubus",
    "vabsdiffs",
    "vabsdiffu",
    "vmaxs",
    "vmaxu",
    "vmins",
    "vminu",
    "vavgs",
    "vavgu",
    "vhaddu",
)
UNARY_OPS = frozenset({"vneg", "vnegss", "vabs", "vabsss"})
COMPARISONS = ("eq", "ne", *(f"{relation}{sign}" for relation in ("ge", "gt", "le", "lt") for sign in "su"))
COMPARE_OPS = frozenset({f"{stem}{relation}" for stem in ("vcmp", "vset") for relation in COMPARISONS})
SUM_OPS = frozenset({"vsads", "vsadu"})
ROW_OPS = frozenset({*LANE_OPS, *UNARY_OPS, *COMPARE_OPS, *SUM_OPS})
DOT_ROWS = frozenset({"dp4a", "dp2a_lo", "dp2a_hi"})
VIDEO_CORES = frozenset({"viaddmax", "viaddmin", "vibmax", "vibmin", "vimax", "vimin", "vimax3", "vimin3"})
PREDICATE_PARTS = (".pred", ".pred_hi", ".pred_lo")
GENERAL_ROWS = {
    ("saturating_add", "i"): "vaddss",
    ("saturating_add", "u"): "vaddus",
    ("saturating_sub", "i"): "vsubss",
    ("saturating_sub", "u"): "vsubus",
    ("max", "i"): "vmaxs",
    ("max", "u"): "vmaxu",
    ("min", "i"): "vmins",
    ("min", "u"): "vminu",
    ("abs_diff", "i"): "vabsdiffs",
    ("abs_diff", "u"): "vabsdiffu",
    ("avg", "u"): "vavgu",
    ("neg", "i"): "vneg",
    ("neg", "u"): "vneg",
}
OPEN = "the packed lane operation {name} has no NVVM lowering yet (#nvvm-math)"


class Packed(Family):
    """Prints packed lane operations, whose operands are 32-bit words or the vectors of lanes that make them."""

    names = frozenset({"simd", "general"})

    @staticmethod
    def _row(name: str) -> tuple[str, str]:
        """The lane operation and the lane count of `name`, a `simd.<op><lanes>` row or the row of a general function on
        a packed type. The operation is empty when no row of the printer computes it."""
        if name.startswith(GENERAL):
            _, function, packed = name.split(".")
            return GENERAL_ROWS.get((function, packed[0]), ""), packed[-1]
        row = name.removeprefix(PREFIX)
        return row[:-1], row[-1:]

    def _average(self, op: str, x: str, y: str, width: int) -> str:
        """The average of two lanes, summed one bit wider so it cannot wrap."""
        wide, signed = f"i{2 * width}", op.endswith("s")
        extend = "sext" if signed else "zext"
        left = self.function.compute(f"{extend} i{width} {x} to {wide}")
        right = self.function.compute(f"{extend} i{width} {y} to {wide}")
        total = self.function.compute(f"add {wide} {left}, {right}")
        bias = "0" if op == "vhaddu" else "1"
        if signed:
            nonnegative = self.function.compute(f"icmp sge {wide} {total}, 0")
            bias = self.function.compute(f"select i1 {nonnegative}, {wide} 1, {wide} 0")
        biased = self.function.compute(f"add {wide} {total}, {bias}")
        halved = self.function.compute(f"{'ashr' if signed else 'lshr'} {wide} {biased}, 1")
        return self.function.compute(f"trunc {wide} {halved} to i{width}")

    def _clamp(self, value: str, wide: str, low: int, high: int) -> str:
        """`value` held between `low` and `high` by two compares and two selects."""
        above = self.function.compute(f"icmp sgt {wide} {value}, {high}")
        capped = self.function.compute(f"select i1 {above}, {wide} {high}, {wide} {value}")
        below = self.function.compute(f"icmp slt {wide} {capped}, {low}")
        return self.function.compute(f"select i1 {below}, {wide} {low}, {wide} {capped}")

    def _compare(self, op: str, left: str, right: str, lanes: int) -> str:
        """The lane masks of a packed comparison: a `vcmp` lane where the relation holds is all ones, the sign extension
        of an LLVM vector compare, and a `vset` lane is 1, its zero extension. Equality takes no sign."""
        width = WORD // lanes
        vector = f"<{lanes} x i{width}>"
        relation = op[4:].rstrip("su")
        predicate = relation if relation in ("eq", "ne") else ("s" if op.endswith("s") else "u") + relation
        x = self.function.compute(f"bitcast i{WORD} {left} to {vector}")
        y = self.function.compute(f"bitcast i{WORD} {right} to {vector}")
        taken = self.function.compute(f"icmp {predicate} {vector} {x}, {y}")
        extend = "sext" if op.startswith("vcmp") else "zext"
        mask = self.function.compute(f"{extend} <{lanes} x i1> {taken} to {vector}")
        return self.function.compute(f"bitcast {vector} {mask} to i{WORD}")

    def _difference(self, op: str, x: str, y: str, width: int) -> str:
        """The distance of two lanes as an unsigned lane: the larger less the smaller, which is exact in the
        lane's width even when the signed difference is not."""
        taken = self.function.compute(f"icmp {'sgt' if op.endswith('s') else 'ugt'} i{width} {x}, {y}")
        larger = self.function.compute(f"select i1 {taken}, i{width} {x}, i{width} {y}")
        smaller = self.function.compute(f"select i1 {taken}, i{width} {y}, i{width} {x}")
        return self.function.compute(f"sub i{width} {larger}, {smaller}")

    def _dot(self, row: str, dtype: Dtype, words: Sequence[str]) -> str:
        """The accumulated dot product of `row`, one NVVM intrinsic of the operands' signedness.

        `idp4a` sums four byte products, and `idp2a` two halfword products with the bytes of `b` at 0 and 1, or 2 and 3
        when `hi` is true."""
        a, b, c = (("i32", word) for word in words)
        sign = "s" if dtype.kind is Kind.SINT else "u"
        if row == "dp4a":
            return self.function.invoke(f"llvm.nvvm.idp4a.{sign}.{sign}", "i32", (a, b, c))
        half = ("i1", "true" if row.endswith("_hi") else "false")
        return self.function.invoke(f"llvm.nvvm.idp2a.{sign}.{sign}", "i32", (a, b, half, c))

    def _join(self, values: Sequence[str], width: int) -> str:
        """The word whose lanes are `values`, low lane first, each an i{width}. A 32-bit value is the word itself."""
        if width == WORD:
            return values[0]
        result = "0"
        for lane, value in enumerate(values):
            placed = self.function.compute(f"zext i{width} {value} to i{WORD}")
            shifted = self.function.compute(f"shl i{WORD} {placed}, {lane * width}")
            result = self.function.compute(f"or i{WORD} {result}, {shifted}")
        return result

    def _lane(self, op: str, operands: Sequence[str], width: int) -> str:
        """One lane's result as an i{width} value, computed from the lanes of its operands."""
        if op in UNARY_OPS:
            return self._unary(op, operands[0], width)
        x, y = operands
        if op.startswith("vabsdiff"):
            return self._difference(op, x, y, width)
        if op.startswith("vmax") or op.startswith("vmin"):
            return self._pick(op, x, y, width)
        if op.startswith("vavg") or op == "vhaddu":
            return self._average(op, x, y, width)
        if op in ("vadd", "vsub"):
            return self.function.compute(f"{'add' if op == 'vadd' else 'sub'} i{width} {x}, {y}")
        return self._saturate(op, x, y, width)

    def _lane_of(self, word: str, shift: int, width: int) -> str:
        """The lane of `word` at bit `shift`, as an integer of `width` bits. A 32-bit lane is the word itself."""
        if width == WORD:
            return word
        moved = self.function.compute(f"lshr i{WORD} {word}, {shift}") if shift else word
        return self.function.compute(f"trunc i{WORD} {moved} to i{width}")

    def _lanes(self, op: str, words: Sequence[str], lanes: int) -> str:
        """The word of `op` computed lane by lane from its operand words, one for a unary op and two otherwise."""
        width = WORD // lanes
        computed = []
        for lane in range(lanes):
            operands = [self._lane_of(word, lane * width, width) for word in words]
            computed.append(self._lane(op, operands, width))
        return self._join(computed, width)

    def _lanewise(self, name: str, words: Sequence[str], span: Span | None) -> str:
        """The word of an operation lane by lane, of a comparison, or of a sum of distances."""
        op, lanes = self._row(name)
        if lanes not in ("2", "4") or op not in ROW_OPS or len(words) != (1 if op in UNARY_OPS else 2):
            raise TargetError(
                name,
                TARGET,
                OPEN.format(name=name),
                "use the operation with two or four lanes and its own arity, the forms this target lowers",
                span=span,
            )
        if op in COMPARE_OPS:
            return self._compare(op, words[0], words[1], int(lanes))
        if op in SUM_OPS:
            return self._sum(op, words[0], words[1], int(lanes))
        return self._lanes(op, words, int(lanes))

    def _pick(self, op: str, x: str, y: str, width: int) -> str:
        """The larger or smaller of two lanes, compared signed when the op's suffix is `s`."""
        larger = op.startswith("vmax")
        compare = {(True, True): "sgt", (True, False): "ugt", (False, True): "slt", (False, False): "ult"}
        taken = self.function.compute(f"icmp {compare[larger, op.endswith('s')]} i{width} {x}, {y}")
        return self.function.compute(f"select i1 {taken}, i{width} {x}, i{width} {y}")

    def _predicate(self, row: str, words: Sequence[str]) -> str:
        """The predicate of one lane of a predicated video max (`a >= b`) or min (`a <= b`).

        It compares in the name's signedness. `pred_hi` takes the high halfword of a 16-bit form, and `pred` and
        `pred_lo` the low lane."""
        stem, _, part = row.rpartition(".")
        core, _, form = stem.partition("_")
        signed, width = form.startswith("s"), 16 if form[1:3] == "16" else WORD
        shift = width if part == "pred_hi" else 0
        x, y = (self._lane_of(word, shift, width) for word in words)
        relation = "ge" if core == "vibmax" else "le"
        return self.function.compute(f"icmp {'s' if signed else 'u'}{relation} i{width} {x}, {y}")

    def _saturate(self, op: str, x: str, y: str, width: int) -> str:
        """A saturating add or subtract: the result in a lane twice as wide, clamped to the lane's range. A `us` sub can
        be negative in the wide lane, so the clamp compares signed."""
        wide, signed = f"i{2 * width}", op.endswith("ss")
        extend = "sext" if signed else "zext"
        left = self.function.compute(f"{extend} i{width} {x} to {wide}")
        right = self.function.compute(f"{extend} i{width} {y} to {wide}")
        combined = self.function.compute(f"{'add' if op.startswith('vadd') else 'sub'} {wide} {left}, {right}")
        low, high = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if signed else (0, (1 << width) - 1)
        clamped = self._clamp(combined, wide, low, high)
        return self.function.compute(f"trunc {wide} {clamped} to i{width}")

    def _sum(self, op: str, left: str, right: str, lanes: int) -> str:
        """The sum of the lane distances as one unsigned word, each distance widened before it is added."""
        width = WORD // lanes
        total = "0"
        for lane in range(lanes):
            x, y = (self._lane_of(word, lane * width, width) for word in (left, right))
            distance = self._difference(op, x, y, width)
            wide = self.function.compute(f"zext i{width} {distance} to i{WORD}")
            total = self.function.compute(f"add i{WORD} {total}, {wide}")
        return total

    def _unary(self, op: str, x: str, width: int) -> str:
        """One lane of a negation or absolute value. A wrapping form stays in the lane width, and an `ss` form computes
        one bit wider, where the lane minimum has room, then clamps the result to the signed range of its lane."""
        saturating = op.endswith("ss")
        wide = f"i{2 * width}" if saturating else f"i{width}"
        value = self.function.compute(f"sext i{width} {x} to {wide}") if saturating else x
        result = self.function.compute(f"sub {wide} 0, {value}")
        if op.startswith("vabs"):
            taken = self.function.compute(f"icmp slt {wide} {value}, 0")
            result = self.function.compute(f"select i1 {taken}, {wide} {result}, {wide} {value}")
        if not saturating:
            return result
        clamped = self._clamp(result, wide, -(1 << (width - 1)), (1 << (width - 1)) - 1)
        return self.function.compute(f"trunc {wide} {clamped} to i{width}")

    def _video(self, row: str, words: Sequence[str]) -> str:
        """A video SIMD function on two or three operands.

        The 16-bit forms combine each of the two lanes of their words, the 32-bit forms combine the whole value, and a
        relu form clamps the result at zero."""
        core, _, form = row.partition("_")
        signed, width = form.startswith("s"), 16 if form[1:3] == "16" else WORD
        combined = []
        for lane in range(WORD // width):
            lanes = [self._lane_of(word, lane * width, width) for word in words]
            combined.append(self._video_lane(core, lanes, width, signed))
        if form.endswith("relu"):
            combined = [self._pick("vmaxs", value, "0", width) for value in combined]
        return self._join(combined, width)

    def _video_lane(self, core: str, values: Sequence[str], width: int, signed: bool) -> str:
        """One lane of a video function. `viaddmax` and `viaddmin` wrap the sum of their first two operands to the lane
        and compare it with the third, while `vimax3`, `vimin3`, `vimax`, `vimin`, `vibmax` and `vibmin` take the
        largest or smallest."""
        pick = ("vmax" if "max" in core else "vmin") + ("s" if signed else "u")
        if core.startswith("viadd"):
            total = self.function.compute(f"add i{width} {values[0]}, {values[1]}")
            return self._pick(pick, total, values[2], width)
        result = values[0]
        for value in values[1:]:
            result = self._pick(pick, result, value, width)
        return result

    def _word(self, operand: Operand) -> str:
        """The operand as its 32-bit word: a packed value is a vector of lanes, bitcast to the word they make."""
        if operand.dtype.kind is not Kind.PACKED:
            return operand.text
        return self.function.compute(f"bitcast {operand.type} {operand.text} to i{WORD}")

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        """The word that `name` computes from `operands`.

        A packed operand or result is a vector of its lanes, so it is bitcast to and from the word the bit sequences
        work on."""
        row, words = name.removeprefix(PREFIX), [self._word(operand) for operand in operands]
        if row in DOT_ROWS:
            return self._dot(row, dtype, words)
        if row.endswith(PREDICATE_PARTS):
            return self._predicate(row, words)
        if row.split("_")[0] in VIDEO_CORES:
            return self._video(row, words)
        result = self._lanewise(name, words, span)
        if dtype.kind is not Kind.PACKED:
            return result
        return self.function.compute(f"bitcast i{WORD} {result} to {ScalarType.of(dtype, span)}")
