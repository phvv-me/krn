import math

from ....compiler.dtypes import F32, F64, Dtype, Kind
from ....compiler.ir import APPROXIMATE, LIBM_PREFIX, Fn
from ....errors import Span, TargetError
from ....facts.catalog import HOST_LIBM, METAL_LIBM, OPENCL_LIBM
from ....facts.targets import Target
from ...operation import register_lowers, register_spelling
from . import nv_half
from .amdgpu import AMDGPU
from .dialect import AIR, HOST, NVVM, SPIRV, dialect_for
from .function import Function
from .header_calls import HEADER_PREFIX
from .literal import Literal
from .llvm_type import TARGET, ScalarType

INTRINSIC = {Fn.SQRT: "sqrt", Fn.ABS: "fabs", Fn.FLOOR: "floor", Fn.CEIL: "ceil", Fn.TRUNC: "trunc", Fn.ROUND: "rint"}
LIBDEVICE = {Fn.EXP: "exp", Fn.LOG: "log"}
MUL_HIGH_NV = frozenset({"__nv_umulhi", "__nv_umul64hi"})
MUL_HIGH = MUL_HIGH_NV | {"air.mul_hi.u.i32", "air.mul_hi.u.i64"}
SUFFIXES = {
    "half": "f16",
    "bfloat": "bf16",
    "float": "f32",
    "double": "f64",
}
ROUNDED = ("add", "mul", "div", "fma", "sqrt", "rcp")
ROUNDED_MODE = {"rd": "rm", "ru": "rp", "rz": "rz"}
ORDERED = frozenset({Fn.MAXIMUM, Fn.MINIMUM})
NO_LOWERING = "the NVVM printer has no lowering for this function yet"
NO_INTEGER = "the function has no integer form; its result is a float"


class MathFunctions:
    """Prints one elementwise function of scalar operands into a function, and returns the SSA name of its result."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def value(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        feature = f"the {fn.value} function on {dtype} scalars"
        if dtype.kind is Kind.FLOAT and dtype.bits == 16:
            llvm_type = ScalarType.of(dtype, span)
            wide = tuple(self.function.compute(f"fpext {llvm_type} {o} to float") for o in operands)
            return self.function.dialect.halved(self.function, self._float(fn, F32, wide), llvm_type)
        if dtype.kind is Kind.FLOAT:
            return self._float(fn, dtype, operands)
        if dtype.kind in (Kind.SINT, Kind.UINT) and fn in ORDERED:
            return self.extremum(fn, dtype, operands)
        raise TargetError(feature, TARGET, NO_INTEGER, "call the function on a float scalar", span=span)

    def libm(self, name: str, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        """A libm function of a float, spelled by the dialect: libdevice's `__nv_<name>` on NVIDIA, the precise Metal
        function on Apple."""
        if dtype.kind is not Kind.FLOAT:
            raise TargetError(
                f"the {name} function on {dtype} scalars",
                TARGET,
                NO_LOWERING,
                "convert the operand to a float with .to(T.f32) first",
                span=span,
            )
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
        return self.function.dialect.halved(self.function, self._libdevice(name, F32, wide), llvm_type)

    def _host_composed(self, name: str, dtype: Dtype, operand: str) -> str:
        """A function the host's C library does not export, composed in float64 and rounded once to the operand's type:
        exp10 as exp2(x * log2(10)), and sinpi, cospi and tanpi as sin, cos and their quotient of pi * x, the same
        formula the float64 reference uses."""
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

    def fast(self, function: str, operands: tuple[str, ...]) -> str:
        """The dialect's approximate form of `function` on float32 operands."""
        form = self.function.dialect.fast_forms[function]
        if " " in form:
            return self.function.compute(f"{form}, {', '.join(operands)}")
        return self.function.call(form, ScalarType.of(F32), operands)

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
                return self.extremum(fn, dtype, operands)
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

    def extremum(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...]) -> str:
        """The maximum or minimum of two operands, where a NaN in either is the result.

        Float32 takes the target's one instruction where it has one, else the compare and select of `pick`, which on a
        tie takes the second operand."""
        if dtype == F32 and (symbol := self.function.dialect.nan_extremum(fn)) is not None:
            return self.function.call(symbol, ScalarType.of(F32), operands)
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
        Metal function on Apple."""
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


HOST_COMPOSED = {
    "exp10": "exp2 of x * log2(10) in float64, rounded to float32",
    "sinpi": "sin of pi * x in float64, rounded to the operand's type",
    "cospi": "cos of pi * x in float64, rounded to the operand's type",
    "tanpi": "sin(pi * x) / cos(pi * x) in float64, rounded to the operand's type",
}


def _spelled(target: Target, name: str, dtype: Dtype) -> str:
    """The symbol a printed name is emitted as on `target`: the dialect's spelling of a libm function or of a vendor's
    approximate form, and the name itself for anything else."""
    if name.startswith(LIBM_PREFIX):
        function = name.removeprefix(LIBM_PREFIX)
        composed = function in HOST_COMPOSED and dtype.bits in (32, 64) and (function != "exp10" or dtype.bits == 32)
        if target.dialect == "host" and composed:
            return HOST_COMPOSED[function]
        return dialect_for(target).libm(function, dtype.bits)
    if name.startswith(APPROXIMATE):
        return dialect_for(target).fast_forms[name.partition(".fast_")[2]]
    return name


register_spelling(NVVM.name, _spelled)
register_spelling(AIR.name, _spelled)
register_lowers(NVVM.name, lambda name: name.startswith((LIBM_PREFIX, HEADER_PREFIX)))
register_lowers(AIR.name, lambda name: name.startswith(LIBM_PREFIX) and name.removeprefix(LIBM_PREFIX) in METAL_LIBM)
register_spelling(SPIRV.name, _spelled)
register_lowers(SPIRV.name, lambda name: name.startswith(LIBM_PREFIX) and name.removeprefix(LIBM_PREFIX) in OPENCL_LIBM)
register_spelling(AMDGPU.name, _spelled)
register_lowers(AMDGPU.name, lambda name: name.startswith(LIBM_PREFIX))
register_lowers(AIR.name, {f"apple.fast_{function}" for function in AIR.fast_forms}.__contains__)
register_lowers(AMDGPU.name, {f"amd.fast_{function}" for function in AMDGPU.fast_forms}.__contains__)
register_lowers(NVVM.name, {f"nv.fast_{function}" for function in NVVM.fast_forms}.__contains__)
register_spelling(HOST.name, _spelled)
register_lowers(HOST.name, lambda name: name.startswith(LIBM_PREFIX) and name.removeprefix(LIBM_PREFIX) in HOST_LIBM)
register_lowers(NVVM.name, lambda name: name.startswith("llvm.nvvm.redux."))
register_lowers(NVVM.name, MUL_HIGH_NV.__contains__)


def _rounded_row(name: str) -> bool:
    op, _, mode = name.removeprefix("rounded.").partition("_")
    return name.startswith("rounded.") and op in ROUNDED and mode in ROUNDED_MODE


register_lowers(NVVM.name, _rounded_row)
register_lowers(AIR.name, lambda name: name.startswith("air."))
