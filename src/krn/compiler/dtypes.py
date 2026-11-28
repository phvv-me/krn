"""Device number types and the arithmetic of the design: the same type stays, a literal adopts the other side's
type, and a mix is implicit only when it is lossless between standard widths."""

import math
import sys
from enum import Enum, StrEnum, auto
from functools import cache
from types import BuiltinFunctionType, FunctionType, ModuleType
from typing import Literal, TypeGuard, get_args, get_origin

from .._internals.dataclass import node
from ..frontend.records import Auto
from ..quantization import Special
from ..types.numbers import floating, integer, rational, scalar

type Sketch = (
    ModuleType | FunctionType | BuiltinFunctionType | floating.Selector | type | int | float | str | Auto | Enum
)


class Kind(StrEnum):
    UINT = auto()
    SINT = auto()
    FLOAT = auto()
    PY_BOOL = auto()
    PY_INT = auto()
    PY_FLOAT = auto()
    PACKED = auto()
    COMPLEX = auto()
    RATIONAL = auto()  # a fraction: its signed numerator, then its unsigned denominator of the same width
    TOKEN = auto()  # an mbarrier arrival: opaque, with no arithmetic and no comparison


FLOAT_NAMES = {
    (16, 10): "f16", (16, 7): "bf16", (32, 23): "f32", (64, 52): "f64", (128, 112): "f128",
    (8, 3): "f8e4m3fn", (8, 2): "f8e5m2", (6, 3): "f6e2m3", (6, 2): "f6e3m2", (4, 1): "f4e2m1", (8, 0): "e8m0",
}  # fmt: skip
FNUZ_NAMES = {(8, 3): "f8e4m3fnuz", (8, 2): "f8e5m2fnuz"}
STANDARD_BITS = (8, 16, 32, 64)


@cache
def _largest(exp_bits: int, man_bits: int, special: Special) -> float:
    """(1 + m / 2^man) * 2^(e - bias) at the top code that stays finite. An IEEE format reserves the all-ones exponent
    for inf and nan, and e4m3fn reserves its all-ones mantissa for nan; the FNUZ bias is one higher. A format wider
    than a Python float, as binary128 is, holds every Python float, so its largest value reads as an infinity."""
    if exp_bits > 11:
        return math.inf
    bias = 2 ** (exp_bits - 1) - 1 + (special is Special.FNUZ)
    top, mantissa = 2**exp_bits - 1, 2**man_bits - 1
    match special:
        case Special.IEEE:
            exp, man = top - 1, mantissa
        case Special.FN:
            exp, man = top, mantissa - 1
        case _:
            exp, man = top, mantissa
    return (1 + man / 2**man_bits) * 2.0 ** (exp - bias)


@node
class Dtype:
    """`bits` is the total width and `man` the mantissa bits of a float. `fnuz` is the FNUZ convention of an fp8 (no
    negative zero, one NaN code, bias one higher), a float of its own beside the OCP format of the same widths.
    PY_INT and PY_FLOAT are Python numbers: literals and runtime dimensions such as `x.shape[0]`, which adopt the type
    of the other operand. PY_BOOL is a Python bool launch argument, which adopts u1 alone; a bool literal is u1 itself.
    An unsigned float such as e8m0 has no sign bit in its width."""

    kind: Kind
    bits: int = 0
    man: int = 0
    lane: Dtype | None = None  # a packed word's lane type: i8x4 is four sint(8) lanes in one 32-bit word
    fnuz: bool = False
    part: Dtype | None = None  # a complex value's float part type: c64 is two f32 parts
    signed: bool = True  # False for e8m0: an exponent-only float with no sign bit, no zero and no subnormal
    packed: bool = False  # two float codes a byte, low nibble first: f4e2m1x2, read-only, packed by a host copy

    @property
    def is_complex(self) -> bool:
        return self.kind is Kind.COMPLEX

    @property
    def is_rational(self) -> bool:
        return self.kind is Kind.RATIONAL

    @property
    def shares_a_byte(self) -> bool:
        """Whether this is a pair of two 4-bit parts held in one byte, the first part in the low 4 bits: c8."""
        return self.part is not None and self.part.bits == 4

    @property
    def parts(self) -> tuple[str, str]:
        """The names of the 2 parts of a pair, in the order it holds them: a complex value or a fraction."""
        return ("num", "den") if self.is_rational else ("real", "imag")

    @property
    def lanes(self) -> int:
        """The number of lanes of a packed word."""
        assert self.lane is not None, f"{self} is not packed"
        return self.bits // self.lane.bits

    @property
    def is_int(self) -> bool:
        return self.kind in (Kind.UINT, Kind.SINT)

    @property
    def container_bits(self) -> int:
        """The width of the narrowest standard integer that holds this integer type: a sub-byte integer is stored in a
        byte, and its range is checked by the arithmetic that uses it, not by its container."""
        return next(width for width in STANDARD_BITS if self.bits <= width)

    @property
    def storage_bytes(self) -> int:
        """The bytes of one element in memory: a sub-byte or narrow float takes a byte, and a bool takes one byte as
        numpy stores it."""
        return max(self.bits, 8) // 8

    @property
    def is_float(self) -> bool:
        return self.kind is Kind.FLOAT

    @property
    def is_py(self) -> bool:
        return self.kind in (Kind.PY_BOOL, Kind.PY_INT, Kind.PY_FLOAT)

    @property
    def standard(self) -> bool:
        return self.bits in STANDARD_BITS

    @property
    def one_per_byte(self) -> bool:
        """Whether an element is one byte holding 0 or 1, as a mask is: the one-bit unsigned type, which a returned or
        global array stores as a byte, and reads back as a NumPy bool."""
        return self.kind is Kind.UINT and self.bits == 1

    @property
    def sub_byte(self) -> bool:
        """Whether an element is packed low lane first into bytes, so it has no byte or pointer of its own: a two- or
        four-bit integer, or a packed float (f4e2m1x2). A load of one yields `widened`; a store is not built."""
        return (self.is_int and self.bits in (2, 4)) or self.packed

    @property
    def widened(self) -> Dtype:
        """The type a load of this element yields: a sub-byte integer widens to the byte type of its sign, a packed
        float to the unpacked code it holds, and any other type is itself."""
        if not self.sub_byte:
            return self
        if self.packed:
            return F4E2M1
        return uint(8) if self.kind is Kind.UINT else sint(8)

    @property
    def arithmetic(self) -> bool:
        """Whether the machine computes in this type. A float of fewer than 16 bits has no instruction: its operators
        and its basic functions read a table of every code (`krn.compiler.tabled`), and anything else goes through
        `.to(T.f32)`. A complex value of two such parts is stored and converted only. A token has no arithmetic at
        all."""
        stored = (self.is_float and self.bits < 16) or (self.part is not None and not self.part.arithmetic)
        return self.kind is not Kind.TOKEN and not stored

    @property
    def max_finite(self) -> float:
        """The largest finite value of a float type. A float rounds, so only a magnitude past this is out of range."""
        if self.fnuz:
            special = Special.FNUZ
        elif (self.bits, self.man) == (8, 3):
            special = Special.FN  # e4m3fn: no infinity, only the all-ones mantissa is NaN
        elif self.bits in (4, 6):
            special = Special.NONE  # e2m1, e2m3, e3m2: every code is a number
        else:
            special = Special.IEEE
        return _largest(self.bits - self.man - int(self.signed), self.man, special)

    def literal_error(self, value: int | float) -> str | None:
        """Why a Python literal of `value` cannot be a value of this type, or None when it can: an integer type takes no
        float, and a literal must fit the type. The kernel literal rule, which a default's fill obeys too."""
        if self.is_int and isinstance(value, float):
            return f"literal {value} is a float, and {self} takes an integer: write an int literal"
        if not self.fits(value):
            return f"literal {value} does not fit {self}"
        return None

    def fits(self, value: float) -> bool:
        """Whether a literal can be this type: ints must be in range, a float is in range up to its largest finite
        value, and inf and nan are always in range."""
        if self.kind is Kind.PY_FLOAT:  # a Python float has no width: it holds every finite double, an int among them
            return not math.isfinite(value) or abs(value) <= sys.float_info.max
        if self.is_float:
            return not math.isfinite(value) or abs(value) <= self.max_finite
        if not self.is_int or value != int(value):
            return False
        low = -(1 << (self.bits - 1)) if self.kind is Kind.SINT else 0
        return low <= value < low + (1 << self.bits)

    def literal(self, value: bool | int | float, what: str) -> bool | int | float:
        """A Python value as this type by the kernel-literal rule: it adopts the type and must fit, else OverflowError
        naming `what`. A bool converts to u1 or a Python bool only, and a number to a number type only. A Python `int`
        or `float` type has no width to adopt, so it takes the number as it is."""
        is_bool = isinstance(value, bool)
        if is_bool != (self.kind is Kind.PY_BOOL) and not (is_bool and self == U1):
            raise TypeError(f"{what} takes {self}, and a Python {type(value).__name__} does not convert to it")
        if self.is_py:
            return value
        if self.part is not None:  # a real number is the complex value with that real part
            return self.part.literal(value, what)
        endless = isinstance(value, float) and not math.isfinite(value) and not self.is_float
        if endless or not self.fits(value):
            raise OverflowError(f"{what} takes {self}, and {value} does not fit it: pass a value in its range")
        return float(value) if self.is_float else int(value)

    def __str__(self) -> str:
        match self.kind:
            case Kind.UINT | Kind.SINT:
                return f"{'u' if self.kind is Kind.UINT else 'i'}{self.bits}"
            case Kind.FLOAT:
                names = FNUZ_NAMES if self.fnuz else FLOAT_NAMES
                name = names.get((self.bits, self.man), f"f{self.bits}e{self.bits - 1 - self.man}m{self.man}")
                return f"{name}x2" if self.packed else name
            case Kind.PACKED:
                return f"{self.lane}x{self.lanes}"
            case Kind.COMPLEX:
                return f"c{self.bits}" if self.bits else "complex"
            case Kind.RATIONAL:
                return f"q{self.bits}"
            case Kind.TOKEN:
                return "token"
            case Kind.PY_BOOL:
                return "bool"
            case _:
                return "int" if self.kind is Kind.PY_INT else "float"


_CANONICAL: dict[Dtype, Dtype] = {}


def canonical(dtype: Dtype) -> Dtype:
    """The one instance of a dtype's value: the first one made, which is the module's constant when it has one. Every
    factory returns through here, so a dtype built from a sketch is `is` the constant it equals."""
    return _CANONICAL.setdefault(dtype, dtype)


def uint(bits: int) -> Dtype:
    return canonical(Dtype(Kind.UINT, bits))


def sint(bits: int) -> Dtype:
    return canonical(Dtype(Kind.SINT, bits))


SUB_BYTE_INTEGERS = (*(uint(bits) for bits in range(1, 8)), *(sint(bits) for bits in range(1, 8)))  # u1..u7, i1..i7


def fp(exponent: int, mantissa: int, *, fnuz: bool = False, signed: bool = True) -> Dtype:
    return canonical(Dtype(Kind.FLOAT, int(signed) + exponent + mantissa, mantissa, fnuz=fnuz, signed=signed))


def packed(lane: Dtype) -> Dtype:
    """Lanes of `lane` in one 32-bit word, low lane first. Integer lanes wrap inside each lane; float lanes have no lane
    arithmetic yet, so a word of them is only loaded, stored and copied."""
    return canonical(Dtype(Kind.PACKED, 32, lane=lane))


def complex_of(part: Dtype) -> Dtype:
    """The complex type of two parts of the float type `part`: `complex_of(F32)` is c64."""
    return canonical(Dtype(Kind.COMPLEX, 2 * part.bits, part=part))


def rational_of(part: Dtype) -> Dtype:
    """The fraction whose numerator is of the signed type `part`: `rational_of(I32)` is q64.

    Its two parts are stored as a pair of `part`, and the second holds the bits of the unsigned denominator."""
    return canonical(Dtype(Kind.RATIONAL, 2 * part.bits, part=part))


def denominator_of(rational: Dtype) -> Dtype:
    """The unsigned type of a fraction's denominator, as wide as its numerator: `denominator_of(Q64)` is u32."""
    return uint(part_of(rational).bits)


def part_of(complex_type: Dtype) -> Dtype:
    """The type of each part of a pair: the float of a complex type, as `part_of(C64)` is F32, and the integer
    of a rational one."""
    if complex_type.part is None:
        raise ValueError(f"{complex_type} is not a complex or a rational type")
    return complex_type.part


F16, BF16, F32, F64 = fp(5, 10), fp(8, 7), fp(8, 23), fp(11, 52)
F128 = fp(15, 112)  # binary128, on the devices with `Feature.FLOAT128`
F4E2M1 = fp(2, 1)  # one code a byte: the element of a float4 host array, read and written as a narrow float
F4E2M1X2 = canonical(Dtype(Kind.FLOAT, 4, 1, packed=True))  # two codes a byte, read-only, packed by the host copy
PY_BOOL, PY_INT, PY_FLOAT = (
    canonical(Dtype(Kind.PY_BOOL)),
    canonical(Dtype(Kind.PY_INT)),
    canonical(Dtype(Kind.PY_FLOAT)),
)
PY_COMPLEX = canonical(Dtype(Kind.COMPLEX, part=PY_FLOAT))  # a complex literal, of no width until it takes one
TOKEN = canonical(Dtype(Kind.TOKEN))
U1, U8, U16, U32, U64, I32, I64 = uint(1), uint(8), uint(16), uint(32), uint(64), sint(32), sint(64)
I8X4, U8X4, I16X2, U16X2 = packed(sint(8)), packed(U8), packed(sint(16)), packed(U16)
F16X2, BF16X2 = packed(F16), packed(BF16)
C32, C64, C128 = complex_of(F16), complex_of(F32), complex_of(F64)
C16 = complex_of(fp(4, 3))  # two f8e4m3fn codes, a byte each: stored and converted, as its parts are
C8 = complex_of(F4E2M1)  # two f4e2m1 codes in one byte, the real one in the low 4 bits: stored and converted
STORED_COMPLEX = frozenset({C8, C16})
COMPLEX = frozenset({C32, C64, C128})  # the complex types a device computes in
Q16, Q32, Q64, Q128 = (rational_of(sint(bits)) for bits in (8, 16, 32, 64))
RATIONAL = frozenset({Q16, Q32, Q64, Q128})
INTEGERS = frozenset({U1, U8, U16, U32, U64, sint(8), sint(16), I32, I64})  # the integers the general functions take
HALF = frozenset({F16, BF16})  # the half precision floats
# the float an integer operand of a float function converts to: the float of its own width, and f16 for the
# integers of 8 bits and fewer, which have no float of their width that computes; a value the float does not hold
# exactly raises in the kernel (owner, 2026-11-17)
FLOAT_OF = {
    **dict.fromkeys(SUB_BYTE_INTEGERS, F16),
    U8: F16,
    sint(8): F16,
    U16: F16,
    sint(16): F16,
    U32: F32,
    I32: F32,
    U64: F64,
    I64: F64,
}
PACKED_DTYPES: dict[type, Dtype] = {
    integer.i8x4: I8X4,
    integer.u8x4: U8X4,
    integer.i16x2: I16X2,
    integer.u16x2: U16X2,
    floating.f16x2: F16X2,
    floating.bf16x2: BF16X2,
    floating.f4e2m1x2: F4E2M1X2,
}


def is_sketch_type[V](found: Sketch | V | None) -> TypeGuard[type[scalar.Scalar]]:
    """Whether a `krn` value is a number type krn has: `T.f16`, `T.u8`, `T.uint[T.L[3]]`, `T.u8x4`."""
    origins = (integer.uint, integer.sint, floating.fp, floating.cfp, rational.frac)
    # by identity: each packed type is one object, and `in` would compare an array argument element by element
    return get_origin(found) in origins or any(found is packed for packed in floating.PACKED)


@cache
def from_sketch[S: scalar.Scalar](sketch: type[S]) -> Dtype:
    """The dtype of a type of `krn.T`: `T.f32` is `fp[L[8], L[23], ieee]`. Of the float conventions only FNUZ is kept,
    as a dtype of its own; the other conventions are the OCP format of their widths. Found once a type: every tensor
    a call makes asks for its element's."""
    if sketch is bool:
        raise TypeError("bool is not a krn type: write T.u1, the one-bit type, for a comparison result or a flag")
    if sketch in floating.PACKED:
        return PACKED_DTYPES[sketch]
    widths = tuple(get_args(arg)[0] for arg in get_args(sketch) if get_origin(arg) is Literal)
    match get_origin(sketch):
        case integer.uint:
            return uint(*widths)
        case integer.sint:
            return sint(*widths)
        case floating.fp:
            return fp(*widths[:2], fnuz=floating.fnuz in get_args(sketch), signed=floating.fnu not in get_args(sketch))
        case floating.cfp:  # a complex type names the float type of its two parts
            return complex_of(from_sketch(get_args(sketch)[0]))
        case rational.frac:  # a rational type names the signed type of its numerator, then its denominator's
            num, den = (from_sketch(part) for part in get_args(sketch))
            if den != uint(num.bits):
                raise TypeError(f"a fraction takes a denominator as wide as its numerator, unsigned: {num} and {den}")
            return rational_of(num)
    raise TypeError(f"{sketch} has no lowering in this slice")


SKETCH: dict[Dtype, type[scalar.Scalar]] = {
    from_sketch(alias): alias
    for module in (integer, floating, rational)
    for name in dir(module)
    if is_sketch_type(alias := getattr(module, name))
}  # the named types of krn.T by dtype
SKETCH[C16], SKETCH[C32], SKETCH[C64], SKETCH[C128] = floating.c16, floating.c32, floating.c64, floating.c128
SKETCH[C8] = floating.c8


def to_sketch(dtype: Dtype) -> type[scalar.Scalar]:
    """The named type of `krn.T` that a dtype stands for."""
    try:
        return SKETCH[dtype]
    except KeyError:
        raise TypeError(f"{dtype} has no named type in krn.T") from None


def as_dtype[V](element: Dtype | Sketch | V) -> Dtype:
    """The dtype of an element type a caller names: a dtype as it is, or a type of `krn.T` (`T.f32`) as its dtype.
    Any other value, whatever its type, is refused with a TypeError that shows it."""
    if isinstance(element, Dtype):
        return element
    if is_sketch_type(element):
        return from_sketch(element)
    raise TypeError(f"{element!r} is not an element type; name one of krn.T, such as T.f32")


class Arithmetic(StrEnum):
    """STRICT is the rule: the same type stays and wraps, a literal adopts the type, and any mix of two types is an
    error that names both. The owner chose it on 2026-10-31. LOSSLESS (value-preserving implicit widening) stays as a
    possible later relaxation and is what the tests use to show what STRICT rejects."""

    LOSSLESS = auto()
    STRICT = auto()

    def common(self, a: Dtype, b: Dtype) -> Dtype | None:
        """The type of `a op b`, or None when the mix needs an explicit conversion. A token joins with nothing, itself
        included, so no operation can take its type."""
        if Kind.TOKEN in (a.kind, b.kind):
            return None
        if a == b:
            return a
        if a.is_py or b.is_py:
            return self._adopt(a, b)
        return self._widen(a, b) if self is Arithmetic.LOSSLESS else None

    @staticmethod
    def _adopt(a: Dtype, b: Dtype) -> Dtype | None:
        py, other = (a, b) if a.is_py else (b, a)
        if other.is_py:
            return None if PY_BOOL in (a, b) else PY_FLOAT if PY_FLOAT in (a, b) else PY_INT
        if py.kind is Kind.PY_BOOL:
            return other if other == U1 else None
        accepts = other.is_float or (other.is_int and py.kind is Kind.PY_INT)
        return other if accepts else None

    @staticmethod
    def _widen(a: Dtype, b: Dtype) -> Dtype | None:
        if a.is_float and b.is_float and a.standard and b.standard:
            return F64 if F64 in (a, b) else F32
        if not (a.is_int and b.is_int and a.standard and b.standard):
            return None
        if a.kind is b.kind:
            return canonical(Dtype(a.kind, max(a.bits, b.bits)))
        unsigned, signed = (a, b) if a.kind is Kind.UINT else (b, a)
        bits = max(signed.bits, 2 * unsigned.bits)
        return sint(bits) if bits <= 64 else None
