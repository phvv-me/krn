"""Prints the packed lane operations of `krn.lang.nv` (`simd.<op><lanes>`) and the general functions on packed types
(`general.<op>.<packed>`, which are the same rows) as plain integer bit sequences, with no inline PTX: each lane is
shifted out of its 32-bit word, computed in a wider integer where a saturation needs the room, clamped by a compare and
a select, truncated, and shifted back in. A packed comparison is an LLVM vector compare of the lanes, sign-extended to
all ones where it holds, and a `vset` comparison zero-extends it to 1 per lane. The rules are: an `ss` result clamps to
the signed range of its lane, a `us` result to `[0, 2**width - 1]`, a min or max compares signed or unsigned by its
suffix, and an absolute difference is the unsigned distance of two lanes, an average rounds ties away from zero when
signed and up when unsigned, `vhaddu` truncates, and a sum of absolute differences adds the distances of its lanes. The
dot products are NVVM's `idp4a` and `idp2a`. The operations outside those rows are refused by name until their lowering
is written.
"""

from typing import TYPE_CHECKING

from krn.compiler.dtypes import BF16, F16, Dtype, Kind
from krn.compiler.ir import Expr, Intrinsic
from krn.errors import TargetError

from .function import Function
from .llvm_type import TARGET, ScalarType
from .math_functions import MathFunctions

if TYPE_CHECKING:
    from .scalars import Scalars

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
VIDEO_CORES = frozenset(  # the `__vi*` names before `_`; vibmax and vibmin pick the lane as vimax and vimin do
    {"viaddmax", "viaddmin", "vibmax", "vibmin", "vimax", "vimin", "vimax3", "vimin3"}
)
PREDICATE_PARTS = (".pred", ".pred_hi", ".pred_lo")  # the predicate results of a predicated video call, by halfword
# the lane operation a general function on a packed type prints, by the sign of its lanes: a label that `_lane`
# computes as a shift-and-compare sequence, not an NVIDIA instruction spelling (no inline PTX is emitted)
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
    ("avg", "u"): "vavgu",  # the signed average is composed half up: vavgs rounds ties away from zero
    ("neg", "i"): "vneg",  # a wrapping negation of each lane, as vnegss saturates
    ("neg", "u"): "vneg",
}
OPEN = "the packed lane operation {name} has no NVVM lowering yet (#nvvm-math)"


class Packed:
    """Prints packed lane operations into one function. `scalars` prints their operands, which are 32-bit words."""

    def __init__(self, function: Function, scalars: Scalars) -> None:
        self.function = function
        self.scalars = scalars

    def value(self, expr: Intrinsic) -> str:
        """The word that `expr` computes from its operands. A packed operand or result is a vector of its lanes, so it
        is bitcast to and from the word the bit sequences work on."""
        if expr.name.removeprefix(PREFIX) in DOT_ROWS:
            return self._dot(expr)
        if expr.name.endswith(PREDICATE_PARTS):
            return self._predicate(expr)
        if expr.name.removeprefix(PREFIX).split("_")[0] in VIDEO_CORES:
            return self._video(expr)
        op, lanes = self._row(expr)
        arity = 1 if op in UNARY_OPS else 2
        if lanes not in ("2", "4") or op not in ROW_OPS or len(expr.args) != arity:
            raise TargetError(
                expr.name,
                TARGET,
                OPEN.format(name=expr.name),
                "use the operation with two or four lanes and its own arity, the forms this target lowers",
                span=expr.span,
            )
        words = [self._word(arg) for arg in expr.args]
        if op in COMPARE_OPS:
            result = self._compare(op, words[0], words[1], int(lanes))
        elif op in SUM_OPS:
            result = self._sum(op, words[0], words[1], int(lanes))
        else:
            result = self._lanes(op, words, int(lanes))
        if expr.dtype.kind is not Kind.PACKED:
            return result
        return self.function.compute(f"bitcast i{WORD} {result} to {ScalarType.of(expr.dtype, expr.span)}")

    def _dot(self, expr: Intrinsic) -> str:
        """The accumulated dot product of `expr`, one NVVM intrinsic of the operands' signedness: `idp4a` sums four byte
        products, and `idp2a` two halfword products with the bytes of `b` at 0 and 1, or 2 and 3 when `hi` is true."""
        a, b, c = (self.scalars.value(arg) for arg in expr.args)
        sign = "s" if expr.dtype.kind is Kind.SINT else "u"
        if expr.name == f"{PREFIX}dp4a":
            return self.function.invoke(f"llvm.nvvm.idp4a.{sign}.{sign}", "i32", (("i32", a), ("i32", b), ("i32", c)))
        half = "true" if expr.name.endswith("_hi") else "false"
        operands = (("i32", a), ("i32", b), ("i1", half), ("i32", c))
        return self.function.invoke(f"llvm.nvvm.idp2a.{sign}.{sign}", "i32", operands)

    def _row(self, expr: Intrinsic) -> tuple[str, str]:
        """The lane operation and the lane count of `expr`, a `simd.<op><lanes>` row or the row of a general
        function on a
        packed type. The operation is empty when no row of the printer computes it."""
        if expr.name.startswith(GENERAL):
            _, function, packed = expr.name.split(".")
            return GENERAL_ROWS.get((function, packed[0]), ""), packed[-1]
        name = expr.name.removeprefix(PREFIX)
        return name[:-1], name[-1:]

    def _lanes(self, op: str, words: list[str], lanes: int) -> str:
        """The word of `op` computed lane by lane from its operand words, one for a unary op and two otherwise."""
        width = WORD // lanes
        computed = []
        for lane in range(lanes):
            operands = [self._lane_of(word, lane * width, width) for word in words]
            computed.append(self._lane(op, operands, width))
        return self._join(computed, width)

    def _join(self, values: list[str], width: int) -> str:
        """The word whose lanes are `values`, low lane first, each an i{width}. A 32-bit value is the word itself."""
        if width == WORD:
            return values[0]
        result = "0"
        for lane, value in enumerate(values):
            placed = self.function.compute(f"zext i{width} {value} to i{WORD}")
            shifted = self.function.compute(f"shl i{WORD} {placed}, {lane * width}")
            result = self.function.compute(f"or i{WORD} {result}, {shifted}")
        return result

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

    def _video(self, expr: Intrinsic) -> str:
        """A video SIMD function on two or three operands. The 16-bit forms combine each of the two lanes of their
        words, the 32-bit forms combine the whole value, and a relu form clamps the result at zero."""
        core, _, form = expr.name.removeprefix(PREFIX).partition("_")
        signed, width = form.startswith("s"), 16 if form[1:3] == "16" else WORD
        words = [self._word(arg) for arg in expr.args]
        combined = []
        for lane in range(WORD // width):
            lanes = [self._lane_of(word, lane * width, width) for word in words]
            combined.append(self._video_lane(core, lanes, width, signed))
        if form.endswith("relu"):
            combined = [self._pick("vmaxs", value, "0", width) for value in combined]
        return self._join(combined, width)

    def _predicate(self, expr: Intrinsic) -> str:
        """The predicate of one lane of a predicated video max or min: `a >= b` for max, `a <= b` for min, in the name's
        signedness. `pred_hi` compares the high halfword of a 16-bit form, and `pred` and `pred_lo` the low lane."""
        stem, _, part = expr.name.removeprefix(PREFIX).rpartition(".")
        core, _, form = stem.partition("_")
        signed, width = form.startswith("s"), 16 if form[1:3] == "16" else WORD
        shift = width if part == "pred_hi" else 0
        x, y = (self._lane_of(self._word(arg), shift, width) for arg in expr.args)
        relation = "ge" if core == "vibmax" else "le"
        return self.function.compute(f"icmp {'s' if signed else 'u'}{relation} i{width} {x}, {y}")

    def _video_lane(self, core: str, values: list[str], width: int, signed: bool) -> str:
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

    def _word(self, arg: Expr) -> str:
        """The operand as its 32-bit word: a packed value is a vector of lanes, bitcast to the word they make."""
        value = self.scalars.value(arg)
        if arg.dtype.kind is not Kind.PACKED:
            return value
        return self.function.compute(f"bitcast {ScalarType.of(arg.dtype, arg.span)} {value} to i{WORD}")

    def _lane_of(self, word: str, shift: int, width: int) -> str:
        """The lane of `word` at bit `shift`, as an integer of `width` bits. A 32-bit lane is the word itself."""
        if width == WORD:
            return word
        moved = self.function.compute(f"lshr i{WORD} {word}, {shift}") if shift else word
        return self.function.compute(f"trunc i{WORD} {moved} to i{width}")

    def _lane(self, op: str, operands: list[str], width: int) -> str:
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

    def _difference(self, op: str, x: str, y: str, width: int) -> str:
        """The distance of two lanes as an unsigned lane: the larger less the smaller, which is exact in the
        lane's width even when the signed difference is not."""
        taken = self.function.compute(f"icmp {'sgt' if op.endswith('s') else 'ugt'} i{width} {x}, {y}")
        larger = self.function.compute(f"select i1 {taken}, i{width} {x}, i{width} {y}")
        smaller = self.function.compute(f"select i1 {taken}, i{width} {y}, i{width} {x}")
        return self.function.compute(f"sub i{width} {larger}, {smaller}")

    def _pick(self, op: str, x: str, y: str, width: int) -> str:
        """The larger or smaller of two lanes, compared signed when the op's suffix is `s`."""
        larger = op.startswith("vmax")
        compare = {(True, True): "sgt", (True, False): "ugt", (False, True): "slt", (False, False): "ult"}
        taken = self.function.compute(f"icmp {compare[larger, op.endswith('s')]} i{width} {x}, {y}")
        return self.function.compute(f"select i1 {taken}, i{width} {x}, i{width} {y}")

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

    def _average(self, op: str, x: str, y: str, width: int) -> str:
        """The average of two lanes, summed one bit wider so it cannot wrap. A signed `vavgs` adds one before it halves
        only when the sum is not negative, which rounds ties away from zero; an unsigned `vavgu` always adds one, and
        `vhaddu` adds none, so it truncates."""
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


PAIR_LANES = {"half2": (F16, "f16"), "bfloat162": (BF16, "bf16")}  # the lane's float type and its intrinsic suffix
PAIR_PREFIXES = tuple(f"{module}." for module in PAIR_LANES)
PAIR_BINARY = {"add": "fadd", "sub": "fsub", "mul": "fmul"}
PAIR_INTRINSIC = {"fma": "fma"}
SIGN_BITS = 0x80008000  # xor flips the sign of both lanes
MAGNITUDE_BITS = 0x7FFF7FFF  # and clears the sign of both lanes


class FloatPair:
    """Prints the float pair rows of the `half2.` and `bfloat162.` catalog rows, a u32 word holding two lanes of one
    float type. An arithmetic row computes on the two-lane vector, which NVPTX lowers to the packed instruction of its
    lane type (`add.rn.f16x2`, `fma.rn.bf16x2`). A maximum or minimum picks each lane with the scalar extremum's
    predicate, since `max.f16x2` from `llvm.maxnum` returns the other lane for a NaN. The sign rows are bit operations,
    exact on every value."""

    def __init__(self, function: Function, scalars: Scalars) -> None:
        self.function = function
        self.scalars = scalars

    def value(self, expr: Intrinsic) -> str:
        """The word or float that `expr` computes from its operands, which are words, or floats for `pack`."""
        module, _, name = expr.name.partition(".")
        dtype, suffix = PAIR_LANES[module]
        lane = ScalarType.of(dtype)
        operands = [self.scalars.value(arg) for arg in expr.args]
        match name:
            case "neg":
                return self.function.compute(f"xor i32 {operands[0]}, {SIGN_BITS}")
            case "abs":
                return self.function.compute(f"and i32 {operands[0]}, {MAGNITUDE_BITS}")
            case "pack":
                return self._pack(lane, *operands)
            case "low" | "high":
                return self._lane(lane, operands[0], 0 if name == "low" else 1)
        return self._arithmetic(name, dtype, suffix, operands)

    def _arithmetic(self, name: str, dtype: Dtype, suffix: str, words: list[str]) -> str:
        """The word of a lane-wise arithmetic row, computed on the vectors of its operands."""
        vector = f"<2 x {ScalarType.of(dtype)}>"
        pairs = [self.function.compute(f"bitcast i32 {word} to {vector}") for word in words]
        if name in PAIR_BINARY:
            result = self.function.compute(f"{PAIR_BINARY[name]} {vector} {pairs[0]}, {pairs[1]}")
        elif name in ("min", "max"):
            result = self._extremum(name, dtype, vector, pairs)
        elif name in PAIR_INTRINSIC:
            arguments = tuple((vector, pair) for pair in pairs)
            result = self.function.invoke(f"llvm.{PAIR_INTRINSIC[name]}.v2{suffix}", vector, arguments)
        else:
            raise TargetError(
                f"the pair row {name}",
                TARGET,
                OPEN.format(name=name),
                "use the two-lane pair form of the operation, which this target lowers",
            )
        return self.function.compute(f"bitcast {vector} {result} to i32")

    def _extremum(self, name: str, dtype: Dtype, vector: str, pairs: list[str]) -> str:
        """The larger or smaller of two pairs, each lane picked with the scalar extremum's predicate, so a NaN in either
        operand of a lane is that lane's result, as `np.maximum` gives it."""
        relation = "gt" if name == "max" else "lt"
        result = "zeroinitializer"
        for index in range(2):
            a, b = (self.function.compute(f"extractelement {vector} {pair}, i32 {index}") for pair in pairs)
            picked = MathFunctions(self.function).pick(relation, dtype, a, b)
            result = self.function.compute(
                f"insertelement {vector} {result}, {ScalarType.of(dtype)} {picked}, i32 {index}"
            )
        return result

    def _lane(self, lane: str, word: str, index: int) -> str:
        """The float32 value of one lane of `word`, widened exactly."""
        vector = f"<2 x {lane}>"
        pair = self.function.compute(f"bitcast i32 {word} to {vector}")
        element = self.function.compute(f"extractelement {vector} {pair}, i32 {index}")
        return self.function.compute(f"fpext {lane} {element} to float")

    def _pack(self, lane: str, lo: str, hi: str) -> str:
        """The word whose low lane is `lo` and high lane is `hi`, each rounded once to the lane type."""
        vector = f"<2 x {lane}>"
        pair = "zeroinitializer"
        for index, value in enumerate((lo, hi)):
            narrow = self.function.compute(f"fptrunc float {value} to {lane}")
            pair = self.function.compute(f"insertelement {vector} {pair}, {lane} {narrow}, i32 {index}")
        return self.function.compute(f"bitcast {vector} {pair} to i32")
