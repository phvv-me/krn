"""Prints the elementwise functions of a scalar as LLVM. LLVM intrinsics name the operations it has exactly, libdevice
(`__nv_*`) computes the transcendentals, and the rest are written as expressions of their operands. Half precision
computes in single precision and rounds once, since libdevice has no half functions. Integer forms exist only where no
overflow check is needed."""

import math

from krn._internals.operation import register_lowers, register_spelling
from krn.compiler.dtypes import F32, F64, Dtype, Kind
from krn.compiler.ir import COMPLEX_FUNCTIONS, LIBM_PREFIX, Fn
from krn.errors import Span, TargetError
from krn.facts.catalog import HOST_LIBM, METAL_LIBM
from krn.facts.targets import Target

from . import header_calls, nv_half
from .dialect import AIR, HOST, NVVM, Dialect, dialect_for
from .function import Function
from .header_calls import HEADER_PREFIX
from .literal import Literal
from .llvm_type import TARGET, ScalarType

INTRINSIC = {Fn.SQRT: "sqrt", Fn.ABS: "fabs", Fn.FLOOR: "floor", Fn.CEIL: "ceil", Fn.TRUNC: "trunc", Fn.ROUND: "rint"}
# the general functions that the scalar printer computes by libdevice, which the operations' rows do not spell
LIBDEVICE = {Fn.EXP: "exp", Fn.LOG: "log"}
# the fast rows the dialect's own forms print
APPROXIMATE = frozenset({"fast.sqrt", "fast.recip", "fast.div", "fast.tanh", "fast.exp2", "fast.rsqrt"})
# the `fast.*` rows and ldexp that libdevice computes, by its name; the `libm.*` rows print through `libm`
LIBDEVICE_ROWS = {
    "fast.exp": "fast_exp", "fast.exp10": "fast_exp10", "fast.log": "fast_log",
    "fast.log2": "fast_log2",
    "fast.log10": "fast_log10", "fast.sin": "fast_sin", "fast.cos": "fast_cos", "fast.tan": "fast_tan",
    "fast.pow": "fast_pow", "ldexp": "ldexp",
}  # fmt: skip
SUFFIXES = {
    "half": "f16",
    "bfloat": "bf16",
    "float": "f32",
    "double": "f64",
}  # the LLVM float types, by intrinsic suffix
# the binary32 operations of the `rounded.<op>_<mode>` rows, each spelled as the NVVM intrinsic
# `llvm.nvvm.<op>.<mode>.f` (`llvm.nvvm.add.rm.f` and its siblings, which compile to PTX `add.rm.f32`); the modes are
# the NVVM spellings of the rounding directions: rd is round toward minus infinity (rm), ru toward plus infinity (rp)
ROUNDED = ("add", "mul", "div", "fma", "sqrt", "rcp")
ROUNDED_MODE = {"rd": "rm", "ru": "rp", "rz": "rz"}
ORDERED = frozenset({Fn.MAXIMUM, Fn.MINIMUM})  # the functions with an integer form, which needs no check
NO_LOWERING = "the NVVM printer has no lowering for this function yet"
COMPLEX_OPEN = "the NVVM printer has no lowering for complex values yet"
NO_INTEGER = "the function has no integer form; its result is a float"


def printed_form(row: str, dialect: Dialect) -> str:
    """The symbol or operation a fast row prints as on `dialect`: the dialect's own approximation for sqrt, reciprocal
    and division, and the libm symbol the row names for the rest. Explanations read it here, so they name the text."""
    match row:
        case "fast.sqrt":
            return dialect.approximate_sqrt
        case "fast.recip":
            return dialect.approximate_reciprocal
        case "fast.div":
            return dialect.approximate_division
        case "fast.tanh":
            return dialect.approximate_tanh
        case "fast.exp2":
            return dialect.approximate_exp2
        case "fast.rsqrt":
            return dialect.approximate_rsqrt
    if row in dialect.fast_forms:
        return dialect.fast_forms[row]
    return dialect.libm(LIBDEVICE_ROWS[row], 32)


class MathFunctions:
    """Prints one elementwise function of scalar operands into a function, and returns the SSA name of its result."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def value(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        feature = f"the {fn.value} function on {dtype} scalars"
        if fn in COMPLEX_FUNCTIONS:
            raise TargetError(
                f"the {fn.value} function",
                TARGET,
                COMPLEX_OPEN,
                "compute on real values: complex arithmetic is not built yet (#complex-arithmetic)",
                span=span,
            )
        if dtype.kind is Kind.FLOAT and dtype.bits == 16:
            llvm_type = ScalarType.of(dtype, span)
            wide = tuple(self.function.compute(f"fpext {llvm_type} {o} to float") for o in operands)
            return self.function.compute(f"fptrunc float {self._float(fn, F32, wide)} to {llvm_type}")
        if dtype.kind is Kind.FLOAT:
            return self._float(fn, dtype, operands)
        if dtype.kind in (Kind.SINT, Kind.UINT) and fn in ORDERED:
            return self._ordered(fn, dtype, operands)
        raise TargetError(feature, TARGET, NO_INTEGER, "call the function on a float scalar", span=span)

    def rounded(self, row: str, operands: tuple[str, ...]) -> str:
        """A `rounded.<op>_<mode>` row: the binary32 operation rounded in the mode its name ends with, as the NVVM
        intrinsic `llvm.nvvm.<op>.<mode>.f`."""
        op, _, mode = row.removeprefix("rounded.").partition("_")
        return self.function.call(f"llvm.nvvm.{op}.{ROUNDED_MODE[mode]}.f", ScalarType.of(F32), operands)

    def libm(self, name: str, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        """A libm function of a float, spelled by the dialect: libdevice's `__nv_<name>` on NVIDIA, the precise Metal
        function on Apple. A half-precision function is the dialect's own half form where it has one, and otherwise
        computes in single precision and rounds once, as `value` does."""
        if dtype.kind is not Kind.FLOAT:
            raise TargetError(
                f"the {name} function on {dtype} scalars",
                TARGET,
                NO_LOWERING,
                "convert the operand to a float with .to(T.f32) first",
                span=span,
            )
        # the float64 exp10 has no composition with a measured bound, so it keeps the host's own call
        composed = name in HOST_COMPOSED and dtype.bits in (32, 64) and (name != "exp10" or dtype.bits == 32)
        if self.function.dialect.name == "host" and composed:
            return self._host_composed(name, dtype, operands[0])
        header = nv_half.recipe(name, dtype) if self.function.dialect.header_half else None
        if header is not None:
            return nv_half.printed(self.function, header, ScalarType.of(dtype, span), operands[0])
        if dtype.bits != 16 or self.function.dialect.native_half:
            return self._libdevice(name, dtype, operands)
        llvm_type = ScalarType.of(dtype, span)
        wide = tuple(self.function.compute(f"fpext {llvm_type} {o} to float") for o in operands)
        return self.function.compute(f"fptrunc float {self._libdevice(name, F32, wide)} to {llvm_type}")

    def _host_composed(self, name: str, dtype: Dtype, operand: str) -> str:
        """A function the host's C library does not export, composed in float64 and rounded once to the operand's type:
        exp10 as exp2(x * log2(10)), and sinpi, cospi and tanpi as sin, cos and their quotient of pi * x, the same
        formula the float64 reference uses. Each composition's measured accuracy is stated where the test checks it."""
        wide = operand if dtype.bits == 64 else self.function.compute(f"fpext float {operand} to double")
        if name == "exp10":
            scaled = self.function.compute(f"fmul double {wide}, {Literal.of(math.log2(10), F64)}")
            value = self.function.call("exp2", "double", (scaled,))
        else:
            angle = self.function.compute(f"fmul double {wide}, {Literal.of(math.pi, F64)}")
            sine = self.function.call("sin", "double", (angle,))
            if name == "sinpi":
                value = sine
            else:
                cosine = self.function.call("cos", "double", (angle,))
                value = cosine if name == "cospi" else self.function.compute(f"fdiv double {sine}, {cosine}")
        if dtype.bits == 64:
            return value
        return self.function.compute(f"fptrunc double {value} to float")

    def named(self, row: str, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        """A printed name of a float scalar: a `libm.<name>` function, a fast row as the dialect's approximate form or
        its libdevice call, or `copysign` or `ldexp` as its libdevice call. A row with no name is refused by name."""
        if row.startswith(LIBM_PREFIX):
            return self.libm(row.removeprefix(LIBM_PREFIX), dtype, operands, span)
        if row.startswith(HEADER_PREFIX):  # the vendor header's own function, linked by the backend's compiler
            return header_calls.printed(self.function, row, ScalarType.of(dtype, span), dtype.bits, operands[0])
        if (row not in LIBDEVICE_ROWS and row not in APPROXIMATE) or dtype.kind is not Kind.FLOAT:
            raise TargetError(
                f"the {row} function on {dtype} scalars",
                TARGET,
                NO_LOWERING,
                "call it on a float operand, or use another function this target prints",
                span=span,
            )
        dialect = self.function.dialect
        match row:
            case "fast.sqrt":
                return dialect.fast_sqrt(self.function, *operands)
            case "fast.recip":
                return dialect.fast_reciprocal(self.function, *operands)
            case "fast.div":
                return dialect.fast_div(self.function, ScalarType.of(dtype, span), *operands)
            case "fast.tanh":
                return dialect.fast_tanh(self.function, *operands)
            case "fast.exp2":
                return dialect.fast_exp2(self.function, *operands)
            case "fast.rsqrt":
                return dialect.fast_rsqrt(self.function, *operands)
        if row in dialect.fast_forms:
            return self.function.call(dialect.fast_forms[row], ScalarType.of(dtype, span), operands)
        if row == "ldexp":
            llvm_type = ScalarType.of(dtype, span)
            x, exponent = operands
            return self.function.invoke(self._symbol(row, dtype), llvm_type, ((llvm_type, x), ("i32", exponent)))
        return self._libdevice(LIBDEVICE_ROWS[row], dtype, operands)

    def fma(self, dtype: Dtype, operands: tuple[str, ...]) -> str:
        """A half-precision fma as `llvm.fma` at its own width, rounded once: the native `f16` or `bf16` form."""
        return self._intrinsic("fma", dtype, operands)

    def _float(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...]) -> str:
        """A float function of a float32 or float64 scalar, written as an expression of its operands."""
        if fn in INTRINSIC:
            return self._intrinsic(INTRINSIC[fn], dtype, operands)
        if fn in LIBDEVICE:
            return self._libdevice(LIBDEVICE[fn], dtype, operands)
        llvm_type = ScalarType.of(dtype)
        one = Literal.of(1.0, dtype)
        match fn:
            case Fn.FMA:
                return self._intrinsic("fma", dtype, operands)
            case Fn.MAXIMUM | Fn.MINIMUM:
                return self._ordered(fn, dtype, operands)
            case Fn.RECIPROCAL:
                return self._binary("fdiv", llvm_type, one, operands[0])
            case Fn.RSQRT:
                return self._binary("fdiv", llvm_type, one, self._intrinsic("sqrt", dtype, operands))
            case _:
                raise TargetError(
                    f"the {fn.value} function on {dtype} scalars",
                    TARGET,
                    NO_LOWERING,
                    "convert the operands with .to(T.f32) first, the type this function is printed on",
                )

    def _ordered(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...]) -> str:
        """Maximum and minimum. A NaN in the first operand is the result, and so is a NaN in the second, since the
        comparison leaves it in place."""
        a, b = operands
        return self.pick("gt" if fn is Fn.MAXIMUM else "lt", dtype, a, b)

    def pick(self, relation: str, dtype: Dtype, a: str, b: str) -> str:
        """`a` when it beats `b`, and for floats also when `a` is NaN: the expression `a > b || a != a ? a : b`. The
        packed pairs and the float atomics fold their extrema with it, so a NaN in either operand is the result."""
        llvm_type = ScalarType.of(dtype)
        taken = self._compare(relation, dtype, a, b)
        if dtype.kind is Kind.FLOAT:
            taken = self.function.compute(f"or i1 {taken}, {self._fcmp('une', llvm_type, a, a)}")
        return self._select(taken, llvm_type, a, b)

    def _compare(self, relation: str, dtype: Dtype, a: str, b: str) -> str:
        """`a` below or above `b` for the relation `lt` or `gt`: ordered for floats, signed or unsigned for integers."""
        llvm_type = ScalarType.of(dtype)
        if dtype.kind is Kind.FLOAT:
            return self._fcmp(f"o{relation}", llvm_type, a, b)
        sign = "s" if dtype.kind is Kind.SINT else "u"
        return self.function.compute(f"icmp {sign}{relation} {llvm_type} {a}, {b}")

    def _intrinsic(self, name: str, dtype: Dtype, operands: tuple[str, ...]) -> str:
        """A call of the LLVM intrinsic `llvm.<name>` at the width of `dtype`, declared once."""
        return self.function.call(f"llvm.{name}.{self._suffix(dtype)}", ScalarType.of(dtype), operands)

    def _libdevice(self, name: str, dtype: Dtype, operands: tuple[str, ...]) -> str:
        """A call of the libm function `name` at the width of `dtype`: libdevice's `__nv_<name>` on NVIDIA, the precise
        Metal function on Apple. A name the dialect lists in `zero_sign_kept` (`zero_sign_kept_half` at 16 bits) returns
        the operand times zero where the operand is a zero, so a signed zero keeps its sign, and a subnormal is flushed
        to the zero of its sign as the device flushes its input."""
        result = self.function.call(self._symbol(name, dtype), ScalarType.of(dtype), operands)
        dialect = self.function.dialect
        if name not in (dialect.zero_sign_kept_half if dtype.bits == 16 else dialect.zero_sign_kept):
            return result
        llvm_type, (x,) = ScalarType.of(dtype), operands
        zero = self.function.compute(f"fcmp oeq {llvm_type} {x}, {Literal.of(0.0, dtype)}")
        signed = self.function.compute(f"fmul {llvm_type} {x}, {Literal.of(0.0, dtype)}")
        return self.function.compute(f"select i1 {zero}, {llvm_type} {signed}, {llvm_type} {result}")

    def _symbol(self, name: str, dtype: Dtype) -> str:
        return self.function.dialect.libm(name, dtype.bits)

    def _binary(self, opcode: str, llvm_type: str, a: str, b: str) -> str:
        return self.function.compute(f"{opcode} {llvm_type} {a}, {b}")

    def _fcmp(self, predicate: str, llvm_type: str, a: str, b: str) -> str:
        return self.function.compute(f"fcmp {predicate} {llvm_type} {a}, {b}")

    def _select(self, cond: str, llvm_type: str, a: str, b: str) -> str:
        return self.function.compute(f"select i1 {cond}, {llvm_type} {a}, {llvm_type} {b}")

    @staticmethod
    def _suffix(dtype: Dtype) -> str:
        return SUFFIXES[ScalarType.of(dtype)]


# The host functions the C library does not export, which the host printer composes in float64 and rounds once. Measured
# on the Mac over 327,713 float32 samples in [-8, 8] and [-1024, 1024] plus every half integer in [-8, 8]: sinpi, cospi
# and tanpi equal their float64 formulas (sin, cos and their quotient of pi * x) in every sample, 0 ulp. The formula is
# accurate to about 1e-12 absolute, and it does not return the exact zeros at integers and half integers (it gives about
# 1.2e-16 there), so the ulp distance from an exact zero is large. exp10 is 0 ulp against the float64 reference.
HOST_COMPOSED = {
    "exp10": "exp2 of x * log2(10) in float64, rounded to float32",
    "sinpi": "sin of pi * x in float64, rounded to the operand's type",
    "cospi": "cos of pi * x in float64, rounded to the operand's type",
    "tanpi": "sin(pi * x) / cos(pi * x) in float64, rounded to the operand's type",
}


def _spelled(target: Target, name: str, dtype: Dtype) -> str:
    """The symbol a printed name is emitted as on `target`: the dialect's spelling of a libm function or of a fast row,
    and the name itself for anything else."""
    if name.startswith(LIBM_PREFIX):
        function = name.removeprefix(LIBM_PREFIX)
        # the float64 exp10 keeps the host's own call, since it has no composition with a measured bound
        composed = function in HOST_COMPOSED and dtype.bits in (32, 64) and (function != "exp10" or dtype.bits == 32)
        if target.dialect == "host" and composed:
            return HOST_COMPOSED[function]
        return dialect_for(target).libm(function, dtype.bits)
    if name.startswith("fast."):
        return printed_form(name, dialect_for(target))
    return name


register_spelling(NVVM.name, _spelled)
register_spelling(AIR.name, _spelled)
register_lowers(NVVM.name, lambda name: name.startswith((LIBM_PREFIX, HEADER_PREFIX, "fast.")))
register_lowers(
    AIR.name,
    lambda name: (
        name.startswith("fast.") or (name.startswith(LIBM_PREFIX) and name.removeprefix(LIBM_PREFIX) in METAL_LIBM)
    ),
)
register_spelling(HOST.name, _spelled)
register_lowers(HOST.name, lambda name: name.startswith(LIBM_PREFIX) and name.removeprefix(LIBM_PREFIX) in HOST_LIBM)
register_lowers(NVVM.name, lambda name: name.startswith("llvm.nvvm.redux."))  # a raw symbol a native row names


def _rounded_row(name: str) -> bool:
    op, _, mode = name.removeprefix("rounded.").partition("_")
    return name.startswith("rounded.") and op in ROUNDED and mode in ROUNDED_MODE


register_lowers(NVVM.name, _rounded_row)  # the directed rows that NVIDIA rounds in one instruction
register_lowers(AIR.name, lambda name: name.startswith("air."))
