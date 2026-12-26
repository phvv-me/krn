from collections.abc import Callable
from functools import partial

from ....compiler.dtypes import BF16, F32, F64, I64, PY_INT, U1, U32, Dtype, Kind
from ....compiler.ir import COMPLEX_FUNCTIONS, Fn, Op
from ....compiler.narrow import format_of, is_narrow, native, warn_composed
from ....errors import Span, TargetError
from .complex_parts import ComplexParts
from .function import Function
from .literal import Literal
from .llvm_type import TARGET, ScalarType
from .math_functions import MathFunctions
from .narrow_floats import NarrowFloats

FLOAT_ARITHMETIC = {Op.ADD: "fadd", Op.SUB: "fsub", Op.MUL: "fmul", Op.DIV: "fdiv"}
FLOAT_COMPARE = {Op.LT: "olt", Op.LE: "ole", Op.GT: "ogt", Op.GE: "oge", Op.EQ: "oeq", Op.NE: "une"}
SIGNED_COMPARE = {Op.LT: "slt", Op.LE: "sle", Op.GT: "sgt", Op.GE: "sge", Op.EQ: "eq", Op.NE: "ne"}
UNSIGNED_COMPARE = {Op.LT: "ult", Op.LE: "ule", Op.GT: "ugt", Op.GE: "uge", Op.EQ: "eq", Op.NE: "ne"}
WRAPPING = {
    Op.ADD: "add",
    Op.SUB: "sub",
    Op.MUL: "mul",
    Op.WADD: "add",
    Op.WSUB: "sub",
    Op.WMUL: "mul",
    Op.AND: "and",
    Op.OR: "or",
    Op.XOR: "xor",
}
LOGICAL = {Op.LAND: "and", Op.LOR: "or"}
SIGN_ALONE = frozenset({"32768", "-32768"})
DIVISION = frozenset({Op.DIV, Op.MOD})
SHIFTS = frozenset({Op.SHL, Op.SHR})
LEFT_SHIFTS = frozenset({Op.SHL})
NO_LOWERING = "the NVVM printer has no lowering for this operator on this type yet"


class Scalars:
    """Prints the operations on scalars into one function and returns, for each, the operand that holds its value: an
    SSA name for an instruction, or the text of a constant."""

    def __init__(self, function: Function) -> None:
        self.function = function
        self.narrow = NarrowFloats(function)
        self.complex = ComplexParts(function)

    def constant_shift(self, op: Op, dtype: Dtype, lhs: str, count: int, span: Span | None) -> str:
        """`lhs << count` or `lhs >> count` by a constant below the width, which LLVM defines, so it needs no select."""
        operand, amount = ScalarType.of(dtype, span), Literal.of(count, dtype, span)
        if op in LEFT_SHIFTS:
            return self._emit(f"shl {operand} {lhs}, {amount}")
        opcode = "ashr" if dtype.kind is Kind.SINT else "lshr"
        return self._emit(f"{opcode} {operand} {lhs}, {amount}")

    def binary(
        self,
        op: Op,
        dtype: Dtype,
        lhs: str,
        rhs: str,
        span: Span | None,
        count: Dtype | None = None,
        *,
        no_wrap: bool = False,
    ) -> str:
        """`lhs op rhs` on operands of `dtype`: a comparison yields an i1, an arithmetic operator the operand type. A
        shift's count has its own type, `count`, which defaults to the operand's. `no_wrap` marks an integer sum,
        difference or product whose signed result never wraps (`nsw`)."""
        if dtype == BF16:
            return self._bfloat(op, lhs, rhs, span)
        if dtype.kind is Kind.COMPLEX:
            return self.complex.binary(op, dtype, lhs, rhs, span)
        operand = ScalarType.of(dtype, span)
        if dtype.kind is Kind.FLOAT:
            if op in FLOAT_COMPARE:
                return self._emit(f"fcmp {FLOAT_COMPARE[op]} {operand} {lhs}, {rhs}")
            if op in FLOAT_ARITHMETIC:
                return self._emit(f"{FLOAT_ARITHMETIC[op]} {operand} {lhs}, {rhs}")
        else:
            if op is Op.MUL_OVERFLOWS:
                return self._product_overflows(dtype, lhs, rhs, span)
            compare = SIGNED_COMPARE if dtype.kind is Kind.SINT else UNSIGNED_COMPARE
            if op in compare:
                return self._emit(f"icmp {compare[op]} {operand} {lhs}, {rhs}")
            if op in WRAPPING or op in LOGICAL:
                return self._wrapping(op, dtype, operand, lhs, rhs, no_wrap)
            if op in DIVISION:
                return self._division(op, dtype, lhs, rhs, span)
            if op in SHIFTS:
                return self._shift(op, dtype, count or dtype, lhs, rhs, span)
        raise self._unlowered(op, dtype.kind, span)

    def _wrapping(self, op: Op, dtype: Dtype, operand: str, lhs: str, rhs: str, no_wrap: bool) -> str:
        """`lhs op rhs` of a wrapping or a logical operator on integers."""
        word = rhs if lhs in SIGN_ALONE else lhs
        sign_alone = op is Op.AND and dtype.bits == 16 and not {lhs, rhs}.isdisjoint(SIGN_ALONE)
        if sign_alone and self.function.dialect.sign_bit_by_difference:
            return self._emit(f"xor {operand} {self._emit(f'and {operand} {word}, 32767')}, {word}")
        flag = " nsw" if no_wrap and op in (Op.ADD, Op.SUB, Op.MUL) else ""
        return self._emit(f"{WRAPPING[op] if op in WRAPPING else LOGICAL[op]}{flag} {operand} {lhs}, {rhs}")

    def _product_overflows(self, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """Whether `lhs * rhs` leaves `dtype`: the overflow flag of LLVM's multiply, which a 64-bit check reads in place
        of a division of the wrapped product, since the card has no 64-bit integer divider. A type under 32 bits
        multiplies in 32, whose product never leaves them. Intel's compiler refuses the flag at every width (IGC
        2.43.9, Arc B70), so 32 and 64 bits divide there."""
        operand = ScalarType.of(dtype, span)
        if dtype.bits < 32:
            return self._product_overflows_wide(dtype, operand, lhs, rhs)
        if dtype in self.function.dialect.product_by_quotient:
            return self._product_overflows_by_quotient(dtype, operand, lhs, rhs)
        pair = f"{{ {operand}, i1 }}"
        symbol = f"llvm.{'s' if dtype.kind is Kind.SINT else 'u'}mul.with.overflow.{operand}"
        product = self.function.invoke(symbol, pair, ((operand, lhs), (operand, rhs)))
        return self._emit(f"extractvalue {pair} {product}, 1")

    def _product_overflows_by_quotient(self, dtype: Dtype, operand: str, lhs: str, rhs: str) -> str:
        """The overflow of a product from its wrapped value: the product overflows when dividing it by a nonzero `lhs`
        gives other than `rhs`."""
        product = self._emit(f"mul {operand} {lhs}, {rhs}")
        if dtype.kind is Kind.UINT:
            zero = self._emit(f"icmp eq {operand} {lhs}, 0")
            divisor = self._emit(f"select i1 {zero}, {operand} 1, {operand} {lhs}")
            quotient = self._emit(f"udiv {operand} {product}, {divisor}")
            wrong = self._emit(f"icmp ne {operand} {quotient}, {rhs}")
            return self._emit(f"and i1 {self._emit(f'xor i1 {zero}, true')}, {wrong}")
        minimum = str(-(1 << (dtype.bits - 1)))
        zero = self._emit(f"icmp eq {operand} {lhs}, 0")
        minus_one = self._emit(f"icmp eq {operand} {lhs}, -1")
        trivial = self._emit(f"or i1 {zero}, {minus_one}")
        divisor = self._emit(f"select i1 {trivial}, {operand} 1, {operand} {lhs}")
        quotient = self._emit(f"sdiv {operand} {product}, {divisor}")
        wrong = self._emit(f"icmp ne {operand} {quotient}, {rhs}")
        general = self._emit(f"and i1 {self._emit(f'xor i1 {trivial}, true')}, {wrong}")
        wraps = self._emit(f"and i1 {minus_one}, {self._emit(f'icmp eq {operand} {rhs}, {minimum}')}")
        return self._emit(f"or i1 {general}, {wraps}")

    def _product_overflows_wide(self, dtype: Dtype, operand: str, lhs: str, rhs: str) -> str:
        """Whether the 32-bit product of `lhs` and `rhs` changes when cut to `dtype` and widened again."""
        extend = "sext" if dtype.kind is Kind.SINT else "zext"
        wide = [self._emit(f"{extend} {operand} {value} to i32") for value in (lhs, rhs)]
        product = self._emit(f"mul i32 {wide[0]}, {wide[1]}")
        narrow = self._emit(f"trunc i32 {product} to {operand}")
        return self._emit(f"icmp ne i32 {self._emit(f'{extend} {operand} {narrow} to i32')}, {product}")

    def _division(self, op: Op, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """Python's `//` and `%` on integers.

        A target that divides 64 bits in software divides in 32 where both operands fit in them, as an index and an
        extent do: 4,000,000 quotients took an M4 Pro 1,309 us and take 146 (2026-12-22)."""
        operand = ScalarType.of(dtype, span)
        unsafe = self._emit(f"icmp eq {operand} {rhs}, 0")
        if dtype.kind is Kind.SINT:
            minimum = self._emit(f"icmp eq {operand} {lhs}, {Literal.of(-(1 << (dtype.bits - 1)), dtype, span)}")
            minus_one = self._emit(f"icmp eq {operand} {rhs}, -1")
            overflow = self._emit(f"and i1 {minimum}, {minus_one}")
            unsafe = self._emit(f"or i1 {unsafe}, {overflow}")
        divisor = self._emit(f"select i1 {unsafe}, {operand} 1, {operand} {rhs}")
        if dtype not in self.function.dialect.divided_in_software or rhs.lstrip("-").isdigit():
            return self._divided(op, dtype, operand, lhs, divisor)
        fits = self._emit(f"icmp ult {operand} {self._emit(f'or {operand} {lhs}, {divisor}')}, {1 << 32}")
        narrow = partial(self._divided_narrow, op, operand, lhs, divisor)
        return self._branched(fits, operand, narrow, partial(self._divided_wide, op, dtype, operand, lhs, divisor))

    def _divided_narrow(self, op: Op, operand: str, lhs: str, divisor: str) -> str:
        """The quotient or the remainder of two operands under 2**32, computed in 32 bits."""
        low = [self._emit(f"trunc {operand} {value} to i32") for value in (lhs, divisor)]
        found = self._emit(f"{'udiv' if op is Op.DIV else 'urem'} i32 {low[0]}, {low[1]}")
        return self._emit(f"zext i32 {found} to {operand}")

    def _divided_wide(self, op: Op, dtype: Dtype, operand: str, lhs: str, divisor: str) -> str:
        """`_divided` after a side effect, or Metal's compiler runs this arm where it is not taken too."""
        self.function.invoke("llvm.sideeffect", "void", ())
        return self._divided(op, dtype, operand, lhs, divisor)

    def _divided(self, op: Op, dtype: Dtype, operand: str, lhs: str, divisor: str) -> str:
        """The quotient or the remainder at the operands' own width, rounded down as Python's."""
        if dtype.kind is Kind.UINT:
            return self._emit(f"{'udiv' if op is Op.DIV else 'urem'} {operand} {lhs}, {divisor}")
        quotient = self._emit(f"sdiv {operand} {lhs}, {divisor}")
        remainder = self._emit(f"srem {operand} {lhs}, {divisor}")
        mixed = self._emit(f"xor {operand} {remainder}, {divisor}")
        nonzero = self._emit(f"icmp ne {operand} {remainder}, 0")
        opposed = self._emit(f"icmp slt {operand} {mixed}, 0")
        adjust = self._emit(f"and i1 {nonzero}, {opposed}")
        if op is Op.DIV:
            lower = self._emit(f"sub {operand} {quotient}, 1")
            return self._emit(f"select i1 {adjust}, {operand} {lower}, {operand} {quotient}")
        raised = self._emit(f"add {operand} {remainder}, {divisor}")
        return self._emit(f"select i1 {adjust}, {operand} {raised}, {operand} {remainder}")

    def _shift(self, op: Op, dtype: Dtype, count: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """`<<` and `>>` on integers."""
        operand, counted = ScalarType.of(dtype, span), ScalarType.of(count, span)
        over = self._emit(f"icmp uge {counted} {rhs}, {dtype.bits}")
        safe = self._emit(f"select i1 {over}, {counted} 0, {counted} {rhs}")
        amount = self._resize(counted, operand, safe, count.bits, dtype.bits)
        if op in LEFT_SHIFTS:
            shifted = self._emit(f"shl {operand} {lhs}, {amount}")
            return self._emit(f"select i1 {over}, {operand} 0, {operand} {shifted}")
        if dtype.kind is Kind.SINT:
            fill = self._emit(f"ashr {operand} {lhs}, {dtype.bits - 1}")
            shifted = self._emit(f"ashr {operand} {lhs}, {amount}")
        else:
            fill = "0"
            shifted = self._emit(f"lshr {operand} {lhs}, {amount}")
        return self._emit(f"select i1 {over}, {operand} {fill}, {operand} {shifted}")

    def _resize(self, source: str, target: str, inner: str, from_bits: int, to_bits: int) -> str:
        """The in-range count `inner` as the operand's type: it is below the width, so a truncation or zero extension
        keeps its value."""
        if from_bits > to_bits:
            return self._emit(f"trunc {source} {inner} to {target}")
        if from_bits < to_bits:
            return self._emit(f"zext {source} {inner} to {target}")
        return inner

    def _bfloat(self, op: Op, lhs: str, rhs: str, span: Span | None) -> str:
        """A bfloat operation is the float32 operation on the widened operands, rounded to bfloat once: LLVM has no
        bfloat arithmetic on the targets the printer takes, and every float32 value is exact in the widening."""
        left, right = self.convert(BF16, F32, lhs, span), self.convert(BF16, F32, rhs, span)
        result = self.binary(op, F32, left, right, span)
        return result if op in FLOAT_COMPARE else self.convert(F32, BF16, result, span)

    def unary(self, op: Op, dtype: Dtype, inner: str, span: Span | None) -> str:
        dtype = I64 if dtype == PY_INT else dtype
        operand = ScalarType.of(dtype, span)
        match op, dtype.kind:
            case Op.NEG, Kind.FLOAT if dtype == BF16:
                negated = self._emit(f"fneg float {self.convert(BF16, F32, inner, span)}")
                return self.convert(F32, BF16, negated, span)
            case Op.NEG, Kind.FLOAT:
                return self._emit(f"fneg {operand} {inner}")
            case Op.NEG, Kind.COMPLEX:
                return self.complex.negated(dtype, inner, span)
            case Op.NEG, (Kind.SINT | Kind.UINT):
                return self._emit(f"sub {operand} 0, {inner}")
            case Op.NOT, Kind.UINT if dtype == U1:
                return self._emit(f"xor {operand} {inner}, true")
            case Op.INVERT, Kind.SINT | Kind.UINT:
                return self._emit(f"xor {operand} {inner}, -1")
        raise self._unlowered(op, dtype.kind, span)

    def convert(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """A conversion between scalar types. A float becomes an integer by `fptosi` or `fptoui`, which the guard before
        it has made defined."""
        if source == target:
            return inner
        if Kind.PACKED in (source.kind, target.kind):
            return self._packed_cast(source, target, inner, span)
        if is_narrow(source) or is_narrow(target):
            return self._narrow_cast(source, target, inner, span)
        if BF16 in (source, target) and F32 not in (source, target) and source != F64:
            return self.convert(F32, target, self.convert(source, F32, inner, span), span)
        if (source, target) == (F32, BF16) and self.function.dialect.bfloat_by_bits:
            return self._bfloat_of_bits(inner)
        if (source, target) == (F64, F32) and self.function.dialect.pairs_misread_doubles:
            return self._float_of_double(inner)
        from_type, to_type = ScalarType.of(source, span), ScalarType.of(target, span)
        match source.kind, target.kind:
            case Kind.UINT, Kind.FLOAT if source == U1:
                return self._emit(f"uitofp i1 {inner} to {to_type}")
            case Kind.UINT, _ if source == U1:
                return self._emit(f"zext i1 {inner} to {to_type}")
            case Kind.FLOAT, Kind.UINT if target == U1:
                return self._emit(f"fcmp une {from_type} {inner}, {Literal.of(0, source, span)}")
            case _, Kind.UINT if target == U1:
                return self._emit(f"icmp ne {from_type} {inner}, 0")
            case Kind.FLOAT, Kind.FLOAT if source == F32 and target.bits == 16:
                return self.function.dialect.halved(self.function, inner, to_type)
            case Kind.FLOAT, Kind.FLOAT:
                opcode = "fpext" if target.bits > source.bits else "fptrunc"
                return self._emit(f"{opcode} {from_type} {inner} to {to_type}")
            case (
                Kind.FLOAT,
                _,
            ):
                opcode = "fptosi" if target.kind is Kind.SINT else "fptoui"
                return self._emit(f"{opcode} {from_type} {inner} to {to_type}")
            case _, Kind.FLOAT:
                opcode = "sitofp" if source.kind is Kind.SINT else "uitofp"
                return self._emit(f"{opcode} {from_type} {inner} to {to_type}")
        return self.truncate(source, target, inner, span)

    def _bfloat_of_bits(self, value: str) -> str:
        """The bfloat nearest an f32, ties to even, from the f32's bits, with no call: half of the last kept place less
        one bit is added, with the last kept bit, and the high 16 bits are the result."""
        bits = self._emit(f"bitcast float {value} to i32")
        high = self._emit(f"lshr i32 {bits}, 16")
        nudged = self._emit(f"add i32 {bits}, 32767")
        rounded = self._emit(f"add i32 {nudged}, {self._emit(f'and i32 {high}, 1')}")
        quiet = self._emit(f"or i32 {high}, 64")
        unordered = self._emit(f"fcmp uno float {value}, {value}")
        chosen = self._emit(f"select i1 {unordered}, i32 {quiet}, i32 {self._emit(f'lshr i32 {rounded}, 16')}")
        return self._emit(f"bitcast i16 {self._emit(f'trunc i32 {chosen} to i16')} to bfloat")

    def _float_of_double(self, value: str) -> str:
        """The float nearest a double, with the double's sign bit written over its own.

        The two bits are equal. Writing one over the other keeps Intel's compiler from narrowing two doubles into a
        pair at once, where it reads the second from the wrong register (docs/upstream/intel-igc-double-pair)."""
        size = self._emit(f"bitcast float {self._emit(f'fptrunc double {value} to float')} to i32")
        high = self._emit(f"lshr i64 {self._emit(f'bitcast double {value} to i64')}, 32")
        sign = self._emit(f"and i32 {self._emit(f'trunc i64 {high} to i32')}, {-(2**31)}")
        bits = self._emit(f"or i32 {self._emit(f'and i32 {size}, {2**31 - 1}')}, {sign}")
        return self._emit(f"bitcast i32 {bits} to float")

    def _narrow_cast(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """A conversion with a narrow float: each narrow side is the target's instruction where `native` has one, and
        otherwise a composition through float32, which holds every narrow value exactly, that warns."""
        if is_narrow(source):
            return self.convert(F32, target, self._narrow_decode(source, inner, span), span)
        return self._narrow_encode(target, self.convert(source, F32, inner, span), span)

    def _narrow_decode(self, dtype: Dtype, code: str, span: Span | None) -> str:
        """The float32 of a narrow code of `dtype`."""
        fmt = format_of(dtype, self.function.dialect.target, span)
        if native(self.function.dialect.target, dtype):
            return self.narrow.decode_native(fmt, code)
        warn_composed(dtype, self.function.dialect.target, span)
        return self.narrow.decode(fmt, code, span)

    def _narrow_encode(self, dtype: Dtype, value: str, span: Span | None) -> str:
        """The narrow code of `dtype` of a float32 value."""
        fmt = format_of(dtype, self.function.dialect.target, span)
        if native(self.function.dialect.target, dtype):
            return self.narrow.encode_native(fmt, value)
        warn_composed(dtype, self.function.dialect.target, span)
        return self.narrow.encode(fmt, value, span)

    def _packed_cast(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """A packed value is the 32-bit word of its lanes, so it converts to an integer through that word, and an
        integer converts to a packed type by reading its bits as the lanes."""
        if source.kind is Kind.PACKED:
            inner = self._emit(f"bitcast {ScalarType.of(source, span)} {inner} to i32")
            source = U32
        if target.kind is Kind.PACKED:
            word = self.convert(source, U32, inner, span)
            return self._emit(f"bitcast i32 {word} to {ScalarType.of(target, span)}")
        return self.truncate(source, target, inner, span)

    def truncate(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """The low bits of an integer in any integer type: an integer conversion never raises. A Python integer is
        the i64 that a launch's integers are, on either side."""
        source, target = (I64 if dtype == PY_INT else dtype for dtype in (source, target))
        if target.bits < source.bits:
            return self._emit(f"trunc {ScalarType.of(source, span)} {inner} to {ScalarType.of(target, span)}")
        return self._widen(source, target, inner, span)

    def bitcast(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """The bits of a value read as another type of the same width: LLVM's `bitcast`, which converts no value. The
        checker has already refused a width mismatch, so the two types always have the same size here."""
        if source == target:
            return inner
        return self._emit(f"bitcast {ScalarType.of(source, span)} {inner} to {ScalarType.of(target, span)}")

    def math(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        if fn in COMPLEX_FUNCTIONS:
            return self.complex.math(fn, dtype, operands, span)
        return MathFunctions(self.function).value(fn, dtype, operands, span)

    def select(self, dtype: Dtype, cond: str, then: str, orelse: str, span: Span | None) -> str:
        result = ScalarType.of(dtype, span)
        return self._emit(f"select i1 {cond}, {result} {then}, {result} {orelse}")

    def _branched(self, test: str, llvm_type: str, then: Callable[[], str], orelse: Callable[[], str]) -> str:
        """What `then` emits where `test` holds, else what `orelse` does: only the arm taken runs."""
        taken, other, joined = (self.function.label(name) for name in ("select.then", "select.else", "select.end"))
        self.function.emit(f"br i1 {test}, label %{taken}, label %{other}")
        arms: list[str] = []
        for label, arm in ((taken, then), (other, orelse)):
            self.function.open(label)
            value = arm()
            arms.append(f"[ {value}, %{self.function.here()} ]")
            self.function.emit(f"br label %{joined}")
        self.function.open(joined)
        return self.function.compute(f"phi {llvm_type} {', '.join(arms)}")

    def _widen(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """Integers of one width keep their bits, since signedness belongs to the operations. A wider target extends by
        the source's signedness."""
        if target.bits == source.bits:
            return inner
        opcode = "sext" if source.kind is Kind.SINT else "zext"
        return self._emit(f"{opcode} {ScalarType.of(source, span)} {inner} to {ScalarType.of(target, span)}")

    def _emit(self, instruction: str) -> str:
        return self.function.compute(instruction)

    @staticmethod
    def _unlowered(op: Op, kind: Kind, span: Span | None) -> TargetError:
        return TargetError(
            f"the {op.name} operator on {kind.value} scalars",
            TARGET,
            NO_LOWERING,
            "convert the operands with .to(...) to a type this target lowers the operator on",
            span=span,
        )
