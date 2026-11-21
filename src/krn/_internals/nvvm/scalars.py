"""Prints scalar expressions of the checked IR as LLVM instructions: constants, arithmetic, comparisons and selects.

A checked operation is printed as its plain instruction. Its failure is a guard the builder emitted before it, a raise
that `Failure` prints, so the instruction runs only where the guard passed, or in a failed lane, which computes a value
that no record or store keeps. Integer division and shifts are the two instructions LLVM makes undefined or poison in
those lanes, so their operands are made safe first. Conversions that need a range check, and the other nodes, are
refused here with the item that builds them named. Each operator printer takes its operands as text, so the tile printer
applies the same instructions to each element of a tile.
"""

from typing import TYPE_CHECKING

from krn._internals.operation import lowers
from krn.compiler.dtypes import BF16, F16, F32, F64, I64, PY_FLOAT, PY_INT, U1, U32, Dtype, Kind
from krn.compiler.ir import (
    COMPLEX_FUNCTIONS,
    TABLE_PREFIX,
    Atomic,
    Binary,
    Bitcast,
    Cast,
    Const,
    Dim,
    Expr,
    Fn,
    FragmentRead,
    Intrinsic,
    Load,
    Math,
    Op,
    Param,
    Select,
    SliceExpr,
    Truncate,
    Unary,
    Var,
    qualified,
)
from krn.compiler.narrow import format_of, is_narrow, native, warn_composed
from krn.compiler.validity import children
from krn.errors import Span, TargetError
from krn.facts.targets import Target

from .asynchrony import TRANSACTION_PREFIXES, AsyncCopy, Transactions
from .atomics import SCOPED_PREFIXES, Atomics
from .bits import BitFields
from .collectives import COLLECTIVE_NAMES, Collectives
from .complex_parts import ComplexParts
from .coordinates import Coordinates
from .function import Function
from .literal import Literal
from .llvm_type import TARGET, ScalarType
from .math_functions import MathFunctions
from .memory import Memory
from .names import llvm_name
from .narrow_floats import NarrowFloats
from .packed import PAIR_PREFIXES, FloatPair, Packed
from .shared_arrays import SharedArrays
from .synchronization import SYNCHRONIZED, Synchronization
from .tables import Tables

if TYPE_CHECKING:
    from collections.abc import Callable

    from .failure import Failure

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
SIGN_ALONE = frozenset({"32768", "-32768"})  # the printed mask of the sign bit of a 16-bit word, unsigned and signed
DIVISION = frozenset({Op.DIV, Op.MOD})
SHIFTS = frozenset({Op.SHL, Op.SHR})
LEFT_SHIFTS = frozenset({Op.SHL})
PYTHON_INT = {Op.ADD: Op.WADD, Op.SUB: Op.WSUB, Op.MUL: Op.WMUL}
BIT_OPERATIONS = frozenset({"popcount", "leading_zeros", "first_set", "reverse_bits"})
NO_LOWERING = "the NVVM printer has no lowering for this operator on this type yet"


def constant_count(op: Op, count: Expr, dtype: Dtype) -> int | None:
    """The count of a shift by a constant below the width of `dtype`, or None for any other operation or count."""
    if op in SHIFTS and isinstance(count, Const) and 0 <= count.value < dtype.bits:
        return int(count.value)
    return None


NODE_OPEN = "the NVVM printer lowers this node in a later item (#nvvm-tiles or #nvvm-math)"
OUTSIDE_PY_INT = (
    "a u64 above the i64 range has no Python int on this route, since the printed text holds a Python int as an i64"
)
OUTSIDE_PY_INT_INSTEAD = "keep the value a u64 instead of a Python int"
SLICE_FEATURE = "a tile slice used as a scalar"
SLICE_REASON = (
    "the printer has no integer value for a slice: it lowers a slice only as the window of a tile load or store, "
    "and not as its start, so `i - 4` on a pipelined loop index has no printed value"
)
SLICE_INSTEAD = "write the start as a plain integer outside the slice, such as a `range` loop index"


COLLECTIVE_PREFIXES = ("warp.", "block.", "grid.", "cluster.")  # the intrinsics with arguments that synchronise lanes
EFFECTFUL_PREFIXES = (
    *COLLECTIVE_PREFIXES,
    *SCOPED_PREFIXES,
    "cache.st",
    "async_copy.",
    *TRANSACTION_PREFIXES,
    "dsmem.",
)  # and the ones that write memory or wait on another block's arrivals


def _effectful(expr: Expr) -> bool:
    """Whether `expr` loads, updates or collects, so that a branch arm holding it must not run where Python skips it. A
    checked operation is not here: capture gives it a statement of its own, which runs only where it is reached."""
    match expr:
        case Load() | Atomic():
            return True
        case Intrinsic(name=name, args=args) if args and name.startswith(EFFECTFUL_PREFIXES):
            return True
    return any(_effectful(child) for child in children(expr))


class Scalars:
    """Prints scalar expressions into one function and returns, for each, the operand that holds its value: an SSA
    name for an instruction, or the text of a constant. In a kernel that can fail, `failure` suppresses the atomic
    updates of a failed lane."""

    def __init__(
        self,
        function: Function,
        target: Target,
        lanes: int,
        failure: Failure | None = None,
        shared: SharedArrays | None = None,
    ) -> None:
        self.function = function
        self.target = target
        self.narrow = NarrowFloats(function)
        self.fragment_reads: Callable[[FragmentRead], str] | None = None  # the tile printer's read, set once it exists
        self.coordinates = Coordinates(function)
        self.collectives = Collectives(function, self, lanes)
        self.atomics = Atomics(function, self, failure, target)
        self.asynchrony = AsyncCopy(function, self, failure)
        self.transactions = Transactions(function, self, failure)
        self.memory = Memory(function, self, failure, SharedArrays(function.dialect) if shared is None else shared)
        self.packed = Packed(function, self)
        self.pairs = FloatPair(function, self)
        self.complex = ComplexParts(function)
        self.bits = BitFields(function, self)
        self.synchronization = Synchronization(function, self.coordinates)

    def value(self, expr: Expr) -> str:
        match expr:
            case Const() if is_narrow(expr.dtype):
                return self._narrow_encode(expr.dtype, self.narrow.constant(float(expr.value)), expr.span)
            case Const():
                return Literal.of(expr.value, expr.dtype, expr.span)
            case Intrinsic(name=name, args=()) if name in SYNCHRONIZED:
                return self.synchronization.value(name, expr.span)
            case Intrinsic(name=name) if name.startswith("async_copy."):
                return self.asynchrony.value(expr)
            case Intrinsic(name=name) if name.startswith(TRANSACTION_PREFIXES):
                return self.transactions.value(expr)
            case Intrinsic(name=name) if name.startswith("dsmem."):
                return self.memory.distributed(expr)
            case Intrinsic(args=()) if isinstance(expr.type, Dtype):
                return self.coordinates.value(expr.name, expr.span)
            case Intrinsic(name=name, args=args) if name.startswith(("fast.", "libm.", "header.")):
                return MathFunctions(self.function).named(name, expr.dtype, tuple(map(self.value, args)), expr.span)
            case Intrinsic(name=name, args=args) if name.startswith("rounded."):
                return MathFunctions(self.function).rounded(name, tuple(map(self.value, args)))
            case Intrinsic(name=name, args=(operand,)) if name in BIT_OPERATIONS:
                return self._bit_operation(name, operand, expr)
            case Intrinsic(name=name) if name.startswith(("simd.", "general.")):
                return self.packed.value(expr)
            case Intrinsic(name=name) if name.startswith(PAIR_PREFIXES):
                return self.pairs.value(expr)
            case Intrinsic(name=name) if name.startswith(SCOPED_PREFIXES):
                return self.atomics.scoped(expr)
            case Intrinsic(name=name) if name.startswith("cache."):
                return self.memory.cached(expr)
            case Intrinsic(name=name) if name.startswith("bits."):
                return self.bits.value(expr)
            case Intrinsic(name=name, args=args) if name.startswith(TABLE_PREFIX):
                return Tables(self.function).value(expr, tuple(map(self.value, args)))
            case Intrinsic(name="ldexp", args=args):
                return MathFunctions(self.function).named("ldexp", expr.dtype, tuple(map(self.value, args)), expr.span)
            case Intrinsic(name="fma", args=args) if expr.dtype in (F16, BF16):
                return MathFunctions(self.function).fma(expr.dtype, tuple(map(self.value, args)))
            case Intrinsic(name="sleep", args=(nanoseconds,)):
                return self.synchronization.sleep(self.value(nanoseconds))
            case Intrinsic(name=name, args=args) if (
                isinstance(expr.type, Dtype) and name not in COLLECTIVE_NAMES and lowers(self.target, name)
            ):
                operands = tuple((ScalarType.of(arg.dtype, arg.span), self.value(arg)) for arg in args)
                return self.function.invoke(name, ScalarType.of(expr.dtype, expr.span), operands)
            case Intrinsic() if isinstance(expr.type, Dtype):
                return self.collectives.value(expr)
            case Atomic():
                return self.atomics.value(expr)
            case FragmentRead() if self.fragment_reads is not None:
                return self.fragment_reads(expr)
            case Load() if isinstance(expr.type, Dtype):
                return self.memory.load(expr)
            case Dim():
                return self.memory.dim(expr)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in LOGICAL and _effectful(rhs):
                return self._lazy_logical(op, lhs, rhs)
            case Binary(op=op, lhs=lhs, rhs=rhs):
                return self.operation(op, lhs, rhs, expr.span)
            case Unary(op=op, operand=operand):
                return self.unary(op, operand.dtype, self.value(operand), expr.span)
            case Truncate(operand=operand):
                source = I64 if operand.dtype == PY_INT else operand.dtype
                return self.truncate(source, expr.dtype, self.value(operand), expr.span)
            case Bitcast(operand=operand):
                return self.bitcast(operand.dtype, expr.dtype, self.value(operand), expr.span)
            case Cast():
                return self._cast(expr)
            case Select(cond=cond, then=then, orelse=orelse) if _effectful(then) or _effectful(orelse):
                return self._lazy_select(expr.dtype, cond, then, orelse, expr.span)
            case Select(cond=cond, then=then, orelse=orelse):
                values = (self.value(cond), self.value(then), self.value(orelse))
                return self.select(expr.dtype, *values, expr.span)
            case Math(fn=fn, args=args, type=Dtype()):
                return self.math(fn, expr.dtype, tuple(self.value(arg) for arg in args), expr.span)
            case Var() if isinstance(expr.type, Dtype):
                return self.function.load(expr.name)
            case Param(path=path) if expr.dtype.part is not None and isinstance(expr.type, Dtype):
                real, imaginary = (f"%{llvm_name(qualified((*path, part)))}" for part in expr.dtype.parts)
                return self.complex.joined(expr.dtype, real, imaginary, expr.span)
            case Param(path=path) if isinstance(expr.type, Dtype):
                word = f"%{llvm_name(qualified(path))}"
                if expr.dtype.kind is Kind.PACKED:  # the launch passes the word, and the lanes are its vector
                    return self.function.compute(f"bitcast i32 {word} to {ScalarType.of(expr.dtype, expr.span)}")
                return word
            case SliceExpr():
                raise TargetError(SLICE_FEATURE, TARGET, SLICE_REASON, SLICE_INSTEAD, span=expr.span)
        raise TargetError(
            type(expr).__name__,
            TARGET,
            NODE_OPEN,
            "write the value with the operators and krn.math functions, which this target lowers",
            span=expr.span,
        )

    def operation(self, op: Op, lhs: Expr, rhs: Expr, span: Span | None) -> str:
        """A binary operation. A Python literal operand adopts the other operand's type, as krn's literals do. A literal
        shift count is an i64, so a count past the operand's width keeps its value until the shift tests it."""
        dtype = rhs.dtype if lhs.dtype.is_py else lhs.dtype
        if dtype == PY_INT:  # literals with no typed operand compute in the i64 that a launch's integers have
            dtype = I64
        count = I64 if rhs.dtype.is_py else rhs.dtype
        left = self.operand(lhs, dtype)
        if (amount := constant_count(op, rhs, dtype)) is not None:
            return self.constant_shift(op, dtype, left, amount, span)
        right = self.operand(rhs, count if op in SHIFTS else dtype)
        return self.binary(op, dtype, left, right, span, count)

    def constant_shift(self, op: Op, dtype: Dtype, lhs: str, count: int, span: Span | None) -> str:
        """`lhs << count` or `lhs >> count` by a constant below the width, which LLVM defines, so it needs no select."""
        operand, amount = ScalarType.of(dtype, span), Literal.of(count, dtype, span)
        if op in LEFT_SHIFTS:
            return self._emit(f"shl {operand} {lhs}, {amount}")
        opcode = "ashr" if dtype.kind is Kind.SINT else "lshr"
        return self._emit(f"{opcode} {operand} {lhs}, {amount}")

    def operand(self, expr: Expr, dtype: Dtype) -> str:
        """An operand printed as `dtype`: a Python literal takes it, anything else is printed as it is."""
        if isinstance(expr, Const) and expr.dtype.is_py:
            return Literal.of(expr.value, dtype, expr.span)
        return self.value(expr)

    def python_int(self, expr: Expr) -> str:
        """An integer that the compiler types as a Python int, such as a block's offset, as an `i64`. Capture guards
        each Python int operation before it reaches here, so these sums and products are the wrapping i64 operators,
        which only ever compute a value the guard has passed."""
        match expr:
            case Const():
                return str(int(expr.value))
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in PYTHON_INT:
                return self.binary(PYTHON_INT[op], I64, self.python_int(lhs), self.python_int(rhs), expr.span)
            case Cast(operand=operand) if operand.dtype.is_py:
                return self.python_int(operand)
            case Cast(operand=operand):
                return self.convert(operand.dtype, I64, self.value(operand), expr.span)
        return self.value(expr)

    def binary(self, op: Op, dtype: Dtype, lhs: str, rhs: str, span: Span | None, count: Dtype | None = None) -> str:
        """`lhs op rhs` on operands of `dtype`: a comparison yields an i1, an arithmetic operator the operand type. A
        shift's count has its own type, `count`, which defaults to the operand's."""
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
                return self._wrapping(op, dtype, operand, lhs, rhs)
            if op in DIVISION:
                return self._division(op, dtype, lhs, rhs, span)
            if op in SHIFTS:
                return self._shift(op, dtype, count or dtype, lhs, rhs, span)
        raise self._unlowered(op, dtype.kind, span)

    def _wrapping(self, op: Op, dtype: Dtype, operand: str, lhs: str, rhs: str) -> str:
        """`lhs op rhs` of a wrapping or a logical operator on integers.

        Where the dialect asks, the sign bit of a 16-bit word is what its size bits leave of it, which reads every bit
        of the word: LLVM 22.1.0 stops the x86 back end on a mask that reads the sign bit alone from the bits of a
        `bfloat` loaded from memory (SimplifyDemandedBits makes an i32 FGETSIGN and shifts it as an i16). LLVM 23.1.0
        has the fix, so this form goes when llvmlite carries it."""
        word = rhs if lhs in SIGN_ALONE else lhs
        sign_alone = op is Op.AND and dtype.bits == 16 and not {lhs, rhs}.isdisjoint(SIGN_ALONE)
        if sign_alone and self.function.dialect.sign_bit_by_difference:
            return self._emit(f"xor {operand} {self._emit(f'and {operand} {word}, 32767')}, {word}")
        return self._emit(f"{WRAPPING[op] if op in WRAPPING else LOGICAL[op]} {operand} {lhs}, {rhs}")

    def _product_overflows(self, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """Whether `lhs * rhs` leaves `dtype`: the overflow flag of LLVM's multiply, which a 64-bit check reads in place
        of a division of the wrapped product, since the card has no 64-bit integer divider. A target whose compiler
        mishandles the intrinsic of a type reads the same flag from the quotient, as
        `_product_overflows_by_quotient` does."""
        operand = ScalarType.of(dtype, span)
        if dtype in self.function.dialect.product_by_quotient:
            return self._product_overflows_by_quotient(dtype, operand, lhs, rhs)
        pair = f"{{ {operand}, i1 }}"
        symbol = f"llvm.{'s' if dtype.kind is Kind.SINT else 'u'}mul.with.overflow.{operand}"
        product = self.function.invoke(symbol, pair, ((operand, lhs), (operand, rhs)))
        return self._emit(f"extractvalue {pair} {product}, 1")

    def _product_overflows_by_quotient(self, dtype: Dtype, operand: str, lhs: str, rhs: str) -> str:
        """The overflow of a product from its wrapped value: the product overflows when dividing it by a nonzero
        `lhs` gives other than `rhs`. A zero `lhs` never overflows, and a minus one `lhs` overflows only for the minimum
        `rhs`, which the division would not show, since the minimum divided by minus one wraps to itself."""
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

    def _division(self, op: Op, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """Python's `//` and `%` on integers. The guard has refused a zero divisor and, for signed operands, the minimum
        divided by minus one, and a failed lane computes the same values as a passing one, so LLVM's undefined divisors
        are replaced by one first: no instruction traps. A signed quotient rounds down, and a remainder takes the
        divisor's sign."""
        operand = ScalarType.of(dtype, span)
        unsafe = self._emit(f"icmp eq {operand} {rhs}, 0")
        if dtype.kind is Kind.SINT:
            minimum = self._emit(f"icmp eq {operand} {lhs}, {Literal.of(-(1 << (dtype.bits - 1)), dtype, span)}")
            minus_one = self._emit(f"icmp eq {operand} {rhs}, -1")
            overflow = self._emit(f"and i1 {minimum}, {minus_one}")
            unsafe = self._emit(f"or i1 {unsafe}, {overflow}")
        divisor = self._emit(f"select i1 {unsafe}, {operand} 1, {operand} {rhs}")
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
        """`<<` and `>>` on integers. LLVM makes a count at or past the width poison, so such a count is replaced by
        zero before the shift, and the result is selected: zero for a left shift and an unsigned right shift, the sign
        for a signed right shift. The count is read as unsigned, so a negative count is past the width too, as the
        hardware reads it."""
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
        dtype = I64 if dtype == PY_INT else dtype  # a Python int is an i64; the IR puts no check on it, so it wraps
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

    def _cast(self, expr: Cast) -> str:
        """A conversion of the IR. A Python int is an i64 in the printed text, so a conversion into one widens exactly
        from every integer narrower than 64 bits. A 64-bit unsigned value past the i64 range has no exact Python int in
        the text, so it is refused rather than wrapped."""
        source = I64 if expr.operand.dtype == PY_INT else expr.operand.dtype
        if isinstance(expr.operand, Param) and expr.operand.dtype == PY_FLOAT:  # a float argument is the double passed
            source = F64
        if expr.dtype == PY_INT and source.kind is Kind.UINT and source.bits == 64:
            raise self._outside_py_int(source, expr.dtype, expr.span)
        target = I64 if expr.dtype == PY_INT else expr.dtype
        return self.convert(source, target, self.value(expr.operand), expr.span)

    def convert(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """A conversion between scalar types. A float becomes an integer by `fptosi` or `fptoui`, which the guard before
        it has made defined. An integer narrows by `trunc`, after the range guard that capture states before it, so the
        low bits are the value there."""
        if source == target:
            return inner
        if Kind.PACKED in (source.kind, target.kind):
            return self._packed_cast(source, target, inner, span)
        if is_narrow(source) or is_narrow(target):
            return self._narrow_cast(source, target, inner, span)
        if (
            BF16 in (source, target) and F32 not in (source, target) and source != F64
        ):  # through float32, exact widening
            return self.convert(F32, target, self.convert(source, F32, inner, span), span)
        if (source, target) == (F32, BF16) and self.function.dialect.bfloat_by_bits:
            return self._bfloat_of_bits(inner)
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
            case Kind.FLOAT, Kind.FLOAT:
                opcode = "fpext" if target.bits > source.bits else "fptrunc"
                return self._emit(f"{opcode} {from_type} {inner} to {to_type}")
            case (
                Kind.FLOAT,
                _,
            ):  # capture guards the value first: a NaN and an out-of-range value raise before this runs
                opcode = "fptosi" if target.kind is Kind.SINT else "fptoui"
                return self._emit(f"{opcode} {from_type} {inner} to {to_type}")
            case _, Kind.FLOAT:
                opcode = "sitofp" if source.kind is Kind.SINT else "uitofp"
                return self._emit(f"{opcode} {from_type} {inner} to {to_type}")
        return self.truncate(source, target, inner, span)

    def _bfloat_of_bits(self, value: str) -> str:
        """The bfloat nearest an f32, ties to even, from the f32's bits, with no call: half of the last kept place less
        one bit is added, with the last kept bit, and the high 16 bits are the result. A carry runs into the exponent,
        which is the next power of two or the infinity. A NaN keeps its high bits and is made quiet."""
        bits = self._emit(f"bitcast float {value} to i32")
        high = self._emit(f"lshr i32 {bits}, 16")
        nudged = self._emit(f"add i32 {bits}, 32767")
        rounded = self._emit(f"add i32 {nudged}, {self._emit(f'and i32 {high}, 1')}")
        quiet = self._emit(f"or i32 {high}, 64")
        unordered = self._emit(f"fcmp uno float {value}, {value}")
        chosen = self._emit(f"select i1 {unordered}, i32 {quiet}, i32 {self._emit(f'lshr i32 {rounded}, 16')}")
        return self._emit(f"bitcast i16 {self._emit(f'trunc i32 {chosen} to i16')} to bfloat")

    def _narrow_cast(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """A conversion with a narrow float: each narrow side is the target's instruction where `native` has one, and
        otherwise a composition through float32, which holds every narrow value exactly, that warns."""
        if is_narrow(source):
            return self.convert(F32, target, self._narrow_decode(source, inner, span), span)
        return self._narrow_encode(target, self.convert(source, F32, inner, span), span)

    def _narrow_decode(self, dtype: Dtype, code: str, span: Span | None) -> str:
        """The float32 of a narrow code of `dtype`."""
        fmt = format_of(dtype, self.target, span)
        if native(self.target, dtype):
            return self.narrow.decode_native(fmt, code)
        warn_composed(dtype, self.target, span)
        return self.narrow.decode(fmt, code, span)

    def _narrow_encode(self, dtype: Dtype, value: str, span: Span | None) -> str:
        """The narrow code of `dtype` of a float32 value."""
        fmt = format_of(dtype, self.target, span)
        if native(self.target, dtype):
            return self.narrow.encode_native(fmt, value)
        warn_composed(dtype, self.target, span)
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

    def native(self, name: str, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        """A printed name of a float scalar, as the scalar printer reads an `Intrinsic` of that name."""
        return MathFunctions(self.function).named(name, dtype, operands, span)

    def select(self, dtype: Dtype, cond: str, then: str, orelse: str, span: Span | None) -> str:
        result = ScalarType.of(dtype, span)
        return self._emit(f"select i1 {cond}, {result} {then}, {result} {orelse}")

    def _lazy_logical(self, op: Op, lhs: Expr, rhs: Expr) -> str:
        """`lhs and rhs` or `lhs or rhs` where `rhs` loads or updates: it runs only in the lanes Python runs it in,
        behind a branch on `lhs`, and a phi takes the result of whichever way was taken."""
        first = self.value(lhs)
        start = self.function.here()
        running, joined = self.function.label("logical.rhs"), self.function.label("logical.end")
        runs, skips = (running, joined) if op is Op.LAND else (joined, running)
        self.function.emit(f"br i1 {first}, label %{runs}, label %{skips}")
        self.function.open(running)
        second = self.value(rhs)
        last = self.function.here()
        self.function.emit(f"br label %{joined}")
        self.function.open(joined)
        decided = "false" if op is Op.LAND else "true"
        return self.function.compute(f"phi i1 [ {decided}, %{start} ], [ {second}, %{last} ]")

    def _lazy_select(self, dtype: Dtype, cond: Expr, then: Expr, orelse: Expr, span: Span | None) -> str:
        """`then if cond else orelse` where an arm loads or updates: only the arm Python takes runs, behind a branch on
        `cond`, and a phi takes its value."""
        test = self.value(cond)
        taken, other, joined = (self.function.label(name) for name in ("select.then", "select.else", "select.end"))
        self.function.emit(f"br i1 {test}, label %{taken}, label %{other}")
        self.function.open(taken)
        first = self.value(then)
        first_end = self.function.here()
        self.function.emit(f"br label %{joined}")
        self.function.open(other)
        second = self.value(orelse)
        second_end = self.function.here()
        self.function.emit(f"br label %{joined}")
        self.function.open(joined)
        result = ScalarType.of(dtype, span)
        return self.function.compute(f"phi {result} [ {first}, %{first_end} ], [ {second}, %{second_end} ]")

    def _widen(self, source: Dtype, target: Dtype, inner: str, span: Span | None) -> str:
        """Integers of one width keep their bits, since signedness belongs to the operations. A wider target extends by
        the source's signedness."""
        if target.bits == source.bits:
            return inner
        opcode = "sext" if source.kind is Kind.SINT else "zext"
        return self._emit(f"{opcode} {ScalarType.of(source, span)} {inner} to {ScalarType.of(target, span)}")

    @staticmethod
    def _outside_py_int(source: Dtype, target: Dtype, span: Span | None) -> TargetError:
        return TargetError(
            f"the conversion from {source} to {target}", TARGET, OUTSIDE_PY_INT, OUTSIDE_PY_INT_INSTEAD, span=span
        )

    def _bit_operation(self, name: str, operand: Expr, expr: Intrinsic) -> str:
        """A bit operation on an integer's pattern, computed by LLVM at the operand's width. A count is widened or
        truncated to the u32 result: zero bits count as the width, and `first_set` of no bit is zero.
        `reverse_bits` keeps the operand's type."""
        width, value = operand.dtype.bits, self.value(operand)
        integer = f"i{width}"
        match name:
            case "reverse_bits":
                return self.function.invoke(f"llvm.bitreverse.{integer}", integer, ((integer, value),))
            case "popcount":
                count = self.function.invoke(f"llvm.ctpop.{integer}", integer, ((integer, value),))
            case "leading_zeros":
                count = self.function.invoke(f"llvm.ctlz.{integer}", integer, ((integer, value), ("i1", "false")))
            case _:  # first_set: the position of the lowest set bit, counted from one
                index = self.function.invoke(f"llvm.cttz.{integer}", integer, ((integer, value), ("i1", "false")))
                position = self._emit(f"add {integer} {index}, 1")
                none = self._emit(f"icmp eq {integer} {value}, 0")
                count = self._emit(f"select i1 {none}, {integer} 0, {integer} {position}")
        result = expr.dtype
        if width == result.bits:
            return count
        opcode = "zext" if width < result.bits else "trunc"
        return self._emit(f"{opcode} {integer} {count} to {ScalarType.of(result, expr.span)}")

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
