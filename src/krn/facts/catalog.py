"""Every device intrinsic, the vendors that lower it, and where numba-cuda-mlir's `cuda` namespace lands in it.

A row lists the vendors with a lowering (`lowered`) and, among them, the ones whose lowering is a software sequence
(`composed`). A row on a vendor outside `lowered` is refused, and the message names the target. The table holds no
source text: each backend writes its own instructions from the row name. `NUMBA_CUDA_MLIR` is the list of names of
numba-cuda-mlir 0.6.0 that the tests check against (copied from nvidia.github.io/numba-cuda-mlir/latest/reference/
kernel.html on 2026-10-31).
"""

import math
import re
import struct
from collections.abc import Callable, Mapping
from dataclasses import field
from fractions import Fraction
from functools import partial, reduce
from operator import and_, or_, xor

from krn._internals.dataclass import node
from krn.frontend.atomic import OPERANDS, AtomicOp

from .targets import Feature, Target, all_targets

type Number = int | float | bool
type Reference = Callable[..., Number | tuple[Number, ...]]


@node
class Param:
    name: str
    kind: str


@node
class Signature:
    params: tuple[Param, ...]
    result: str
    types: tuple[str, ...]


def sig(text: str, *, T: str = "") -> Signature:
    """Parse scalar, constant, and ref/out element contracts with optional global/shared space."""
    parameters, result = text.split("->")
    return Signature(
        tuple(
            Param(name.strip(), " ".join(kind.split()))
            for item in parameters.split(",")
            if item.strip()
            for name, kind in (item.split(":", 1),)
        ),
        result.strip(),
        tuple(T.split()),
    )


@node
class Entry:
    name: str
    summary: str
    lowered: frozenset[str]  # the vendors that lower the row; any other target refuses the call
    feature: Feature | None = None
    note: str = ""
    numba: tuple[str, ...] = field(default=())  # the names in numba-cuda-mlir this entry covers
    composed: frozenset[str] = frozenset()  # the vendors among `lowered` whose lowering is a software sequence
    signature: Signature | None = None
    reference: Reference | None = None
    sm: int = 0
    parts: tuple[str, ...] = ()
    atomic: tuple[AtomicOp, str] | None = None
    collective: bool = False  # every lane of its group must reach it: a barrier, or a lane-exchanging operation
    impure: bool = (
        False  # changes state that a second evaluation would repeat: a write, an arrival, a fence or a collective
    )

    def lowers(self, target: Target) -> bool:
        """The target's printer spells the row, and the target's level meets the minimum the row names (no minimum on
        a target without a level)."""
        return target.dialect in {_PRINTERS[vendor] for vendor in self.lowered} and (
            target.level is None or target.level >= self.sm
        )

    def available_on(self, target: Target) -> bool:
        """The feature this entry needs is present and the target lowers the row, the test capture and admission share."""
        return (self.feature is None or target.has(self.feature)) and self.lowers(target)


_ALL_VENDORS = frozenset({"nv", "amd", "apple", "cpu", "intel"})
_PRINTERS = {target.vendor: target.dialect for target in all_targets()}  # the printer each vendor's row is spelled by
_NV_ONLY = frozenset({"nv"})  # NVIDIA SIMD rows: `krn.lang.nv` SIMD and the dot products krn.math prints on NVIDIA


def _axes(name: str, summary: str, lowered: frozenset[str], numba: str) -> list[Entry]:
    return [Entry(f"{name}.{a}", summary, lowered, numba=(f"{numba}.{a}",)) for a in "xyz"]


_LOCKSTEP = "a backend that runs the threads of a block one after the other cannot exchange values"
_CLUSTER_NOTE = "clusters need NVIDIA cluster instructions and a cluster launch"


def _warp_reduce_reference(op: str, *values: int, bits: int, kind: str) -> int:
    mask = (1 << bits) - 1
    words = [v & mask for v in values]
    ordered = [_signed(v, bits) for v in words] if kind == "s" else words
    if op == "add":
        result = sum(words)
    elif op in ("min", "max"):
        result = (min if op == "min" else max)(ordered)
    else:
        result = reduce({"and": and_, "or": or_, "xor": xor}[op], words)
    return _signed(result & mask, bits) if kind == "s" else result & mask


# Standard-library reference semantics; vendor lowerings are independent below.
def _inverse_erf(x: float) -> float:
    if abs(x) == 1:
        return math.copysign(math.inf, x)
    if abs(x) > 1:
        return math.nan
    w = -math.log1p(-x * x)
    coefficients = (
        (
            2.81022636e-08,
            3.43273939e-07,
            -3.5233877e-06,
            -4.39150654e-06,
            0.00021858087,
            -0.00125372503,
            -0.00417768164,
            0.246640727,
            1.50140941,
        )
        if w < 5
        else (
            -0.000200214257,
            0.000100950558,
            0.00134934322,
            -0.00367342844,
            0.00573950773,
            -0.0076224613,
            0.00943887047,
            1.00167406,
            2.83297682,
        )
    )
    w = w - 2.5 if w < 5 else math.sqrt(w) - 3
    p = 0.0
    for coefficient in coefficients:
        p = coefficient + p * w
    value = p * x
    for _ in range(4):
        value -= (math.erf(value) - x) / (2 / math.sqrt(math.pi) * math.exp(-value * value))
    return value


def _float_bits(x: float) -> int:
    try:
        return int.from_bytes(struct.pack("<f", x), "little")
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def _bits_float(x: int) -> float:
    return struct.unpack("<f", x.to_bytes(4, "little"))[0]


def _small_fma(a: float, b: float, c: float, *, bf: bool) -> float:
    if not all(map(math.isfinite, (a, b, c))):
        try:
            return math.fma(a, b, c)
        except ValueError:
            return math.nan
    value = Fraction(a) * Fraction(b) + Fraction(c)
    if not value:
        return math.fma(a, b, c)
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** exponent:
        exponent -= 1
    mantissa, low, high = (7, -126, 127) if bf else (10, -14, 15)
    quantum = Fraction(2) ** (max(low, min(high, exponent)) - mantissa)
    rounded = round(magnitude / quantum) * quantum
    if rounded >= Fraction(2) ** (high + 1):
        return math.copysign(math.inf, float(value))
    return math.copysign(float(rounded), float(value))


def _math_reference(name: str, *values: Number, bits: int, kind: str) -> Number | tuple[Number, ...]:
    """Standard-library semantics, independent of vendor approximations."""
    x = float(values[0])
    match name:
        case "sincos":
            return math.sin(x), math.cos(x)
        case "frexp":
            return math.frexp(x)
        case "erfinv":
            return _inverse_erf(x)
        case "erfcinv":
            value = _inverse_erf(1 - x)
            if math.isfinite(value):
                for _ in range(4):
                    value += (math.erfc(value) - x) / (2 / math.sqrt(math.pi) * math.exp(-value * value))
            return value
        case "erfcx":
            if x < 25:
                return math.exp(x * x) * math.erfc(x)
            term, total = 1.0, 1.0
            for n in range(1, 20):
                term *= -(2 * n - 1) / (2 * x * x)
                total += term
            return total / (math.sqrt(math.pi) * x)
        case "fma":
            if bits == 16:
                return _small_fma(*map(float, values), bf=kind == "bf")
            if bits == 64:
                try:
                    return math.fma(*map(float, values))
                except ValueError:
                    return math.nan
                except OverflowError:
                    return math.copysign(math.inf, x * float(values[1]))
            return _rounded_reference("fma", "rn", *values, bits=bits, kind=kind)
        case "recip":
            return math.copysign(math.inf, x) if x == 0 else 1 / x
        case "rsqrt":
            return math.copysign(math.inf, x) if x == 0 else math.nan if x < 0 else 1 / math.sqrt(x)
        case "nextafter":
            y = float(values[1])
            if bits == 64:
                return math.nextafter(x, y)
            if math.isnan(x) or math.isnan(y):
                return math.nan
            if x == y:
                return y
            word = _float_bits(x)
            if x == 0:
                return _bits_float((0x80000000 if y < 0 else 0) | 1)
            return _bits_float(word + (1 if (y > x) == (x > 0) else -1))
        case "frexp_mantissa":
            return math.frexp(x)[0]
        case "frexp_exponent":
            return math.frexp(x)[1]
        case "exp10":
            try:
                return 10.0**x
            except OverflowError:
                return math.inf
        case "div":
            y = float(values[1])
            if y == 0:
                return (
                    math.nan
                    if x == 0 or math.isnan(x)
                    else math.copysign(math.inf, math.copysign(1, x) * math.copysign(1, y))
                )
            return x / y
        case "ldexp":
            try:
                return math.ldexp(x, int(values[1]))
            except OverflowError:
                return math.copysign(math.inf, x)
    functions: dict[str, Callable[..., float]] = {
        "erf": math.erf,
        "erfc": math.erfc,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "hypot": math.hypot,
        "fmod": math.fmod,
        "sin": math.sin,
        "cos": math.cos,
        "sqrt": math.sqrt,
        "tanh": math.tanh,
        "exp2": math.exp2,
        "exp": math.exp,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "pow": math.pow,
        "copysign": math.copysign,
    }
    if name in {"log", "log2", "log10"} and x == 0:
        return -math.inf
    if name == "pow" and x == 0 and values[1] < 0:
        odd = float(values[1]).is_integer() and int(values[1]) % 2 == 1
        return -math.inf if odd and math.copysign(1.0, x) < 0 else math.inf
    try:
        return functions[name](*values)
    except ValueError:
        return math.nan
    except OverflowError:
        negative = name == "pow" and x < 0 and float(values[1]).is_integer() and int(values[1]) % 2 == 1
        return -math.inf if negative else math.inf


def _bit_reference(name: str, *values: int, bits: int, kind: str) -> int:
    mask = (1 << bits) - 1
    x = values[0] & mask
    match name:
        case "bfe":
            position, length = (v & 255 for v in values[1:])
            if not length:
                return 0
            sign = (x >> min(position + length - 1, bits - 1)) & 1 if kind == "s" else 0
            result = (x >> position) & ((1 << length) - 1)
            if sign:
                result |= mask ^ ((1 << min(length, bits)) - 1)
                if position + length > bits:
                    result |= mask ^ ((1 << max(bits - position, 0)) - 1)
            return result & mask
        case "bfi":
            base, position, length = values[1:]
            position, length = position & 255, length & 255
            field = (((1 << length) - 1) << position) & mask
            return (base & ~field | x << position & field) & mask
        case "byte_perm":
            y, selector = values[1:]
            source = x | y << 32
            result = 0
            for n in range(4):
                control = selector >> (4 * n) & 15
                byte = source >> (8 * (control & 7)) & 255
                result |= ((255 if byte & 128 else 0) if control & 8 else byte) << (8 * n)
            return result
        case "lop3":
            b, c, table = values[1:]
            return sum(
                ((table >> (((x >> i & 1) << 2) | ((b >> i & 1) << 1) | (c >> i & 1))) & 1) << i for i in range(32)
            )
    hi, shift = values[1:]
    shift = min(shift, 32) if name.endswith("c") else shift & 31
    pair = hi << 32 | x
    return ((pair << shift >> 32) if name.startswith("funnelshift_l") else pair >> shift) & 0xFFFFFFFF


def _signed(x: int, width: int) -> int:
    return (x ^ (1 << (width - 1))) - (1 << (width - 1))


def _dot_reference(name: str, a: int, b: int, c: int, *, bits: int, kind: str) -> int:
    width, count, start = (8, 4, 0) if name == "dp4a" else (16, 2, 2 if name == "dp2a_hi" else 0)
    for i in range(count):
        left, right = a >> (width * i) & ((1 << width) - 1), b >> (8 * (i + start)) & 255
        c += (_signed(left, width) if kind == "s" else left) * (_signed(right, 8) if kind == "s" else right)
    return c & 0xFFFFFFFF


_SIMD_NAMES = (
    "vadd", "vsub", "vaddss", "vaddus", "vsubss", "vsubus", "vabsdiffs", "vabsdiffu", "vmaxs", "vmaxu", "vmins",
    "vminu", "vavgs", "vavgu", "vhaddu", "vneg", "vnegss", "vabs", "vabsss",
    *(prefix + name for prefix in ("vcmp", "vset")
      for name in ("eq", "ne", "ges", "geu", "gts", "gtu", "les", "leu", "lts", "ltu")),
)  # fmt: skip
SIMD_UNARY = ("vneg", "vnegss", "vabs", "vabsss")


def _simd_reference(op: str, lanes: int, a: int, b: int = 0, *, bits: int, kind: str) -> int:
    width, result = 32 // lanes, 0
    mask = (1 << width) - 1
    for lane in range(lanes):
        x, y = (a >> (lane * width)) & mask, (b >> (lane * width)) & mask
        if (op.endswith("s") and not op.endswith("us")) or op in ("vneg", "vabs"):
            x, y = _signed(x, width), _signed(y, width)
        if op.startswith(("vcmp", "vset")):
            relation = op[4:].rstrip("su")
            yes = {
                "eq": x == y,
                "ne": x != y,
                "ge": x >= y,
                "gt": x > y,
                "le": x <= y,
                "lt": x < y,
            }[relation]
            value = (mask if op.startswith("vcmp") else 1) if yes else 0
        elif op.startswith("vadd"):
            value = x + y
        elif op.startswith("vsub"):
            value = x - y
        elif op.startswith("vabsdiff"):
            value = abs(x - y)
        elif op.startswith("vmax"):
            value = max(x, y)
        elif op.startswith("vmin"):
            value = min(x, y)
        elif op.startswith("vavg"):
            value = (x + y + (1 if op == "vavgu" or x + y >= 0 else 0)) >> 1
        elif op == "vhaddu":
            value = (x + y) >> 1
        elif op.startswith("vneg"):
            value = -x
        else:
            value = abs(x)
        if op.endswith("ss"):
            value = max(-(1 << (width - 1)), min((1 << (width - 1)) - 1, value))
        elif op.endswith("us"):
            value = max(0, min(mask, value))
        result |= (value & mask) << (lane * width)
    return result


def _packed_decode(word: int, bf: bool) -> float:
    return _bits_float((word & 65535) << 16) if bf else struct.unpack("<e", (word & 65535).to_bytes(2, "little"))[0]


def _packed_encode(value: float, bf: bool) -> int:
    if not bf:
        try:
            return int.from_bytes(struct.pack("<e", value), "little")
        except OverflowError:
            return 0xFC00 if value < 0 else 0x7C00
    # Round the binary64 significand directly, avoiding a binary32 double rounding.
    word = int.from_bytes(struct.pack("<d", value), "little")
    sign = (word >> 48) & 0x8000
    if not math.isfinite(value):
        return sign | (0x7FC0 if math.isnan(value) else 0x7F80)
    if value == 0:
        return sign
    exponent = math.frexp(abs(value))[1] - 1
    quantum = math.ldexp(1.0, max(exponent - 7, -133))
    rounded = round(abs(value) / quantum)
    if exponent < -126:
        return sign | rounded
    if rounded == 256:
        rounded, exponent = 128, exponent + 1
    return sign | (0x7F80 if exponent > 127 else ((exponent + 127) << 7) | (rounded - 128))


def _fused(a: float, b: float, c: float, bf: bool) -> float:
    """a * b + c rounded once to the lane type. binary64 holds the product but may round the sum a second time, which
    can land on a midpoint of the lane type, so a finite sum is rounded from its exact value. An exact zero keeps the
    sign binary64 gives it."""
    if not all(map(math.isfinite, (a, b, c))):
        return math.fma(a, b, c)
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        return math.fma(a, b, c)
    precision, least = (8, -133) if bf else (11, -24)
    magnitude = abs(exact)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    quantum = Fraction(2) ** max(exponent - precision + 1, least)
    rounded = float(round(magnitude / quantum) * quantum)
    return rounded if exact > 0 else -rounded


def _packed_reference(op: str, bf: bool, *values: Number, bits: int, kind: str) -> Number:
    if op == "pack":
        return _packed_encode(float(values[0]), bf) | _packed_encode(float(values[1]), bf) << 16
    if op in ("low", "high"):
        return _packed_decode(int(values[0]) >> (16 if op == "high" else 0), bf)
    if op == "neg":
        return int(values[0]) ^ 0x80008000
    if op == "abs":
        return int(values[0]) & 0x7FFF7FFF
    result = 0
    for lane in range(2):
        args = [_packed_decode(int(v) >> (16 * lane), bf) for v in values]
        a = args[0]
        match op:
            case "add":
                value = a + args[1]
            case "sub":
                value = a - args[1]
            case "mul":
                value = a * args[1]
            case "fma":
                value = _fused(a, args[1], args[2], bf)
            case "min":
                value = args[1] if math.isnan(a) else a if math.isnan(args[1]) else min(a, args[1])
            case "max":
                value = args[1] if math.isnan(a) else a if math.isnan(args[1]) else max(a, args[1])
            case "neg":
                value = -a
            case _:
                value = abs(a)
        if op in ("min", "max") and a == args[1] == 0:
            negative = math.copysign(1, a) < 0
            other_negative = math.copysign(1, args[1]) < 0
            value = -0.0 if (negative or other_negative if op == "min" else negative and other_negative) else 0.0
        result |= _packed_encode(value, bf) << (lane * 16)
    return result


# The precise Metal function of each libm name krn lowers, read by the AIR printer and by the catalog alike. Metal's fast
# forms (air.fast_*) are never used: a row named `fast.<name>` prints the precise `<name>` function on Apple, which the
# AIR dialect resolves by dropping `fast_`, so the two targets differ in the bits of a result, never in its accuracy
# class. A name missing here has no precise Metal function, and is refused.
METAL_LIBM: Mapping[str, str] = {
    "exp": "air.exp", "exp2": "air.exp2", "exp10": "air.exp10", "log": "air.log", "log2": "air.log2",
    "log10": "air.log10", "sin": "air.sin", "cos": "air.cos", "tan": "air.tan", "asin": "air.asin",
    "acos": "air.acos", "atan": "air.atan", "atan2": "air.atan2", "tanh": "air.tanh", "pow": "air.pow",
    "rsqrt": "air.rsqrt", "fmod": "air.fmod", "nextafter": "air.nextafter", "ldexp": "air.ldexp",
    "copysign": "llvm.copysign", "round": "air.round", "sinh": "air.sinh", "cosh": "air.cosh", "asinh": "air.asinh",
    "acosh": "air.acosh", "atanh": "air.atanh", "sinpi": "air.sinpi", "cospi": "air.cospi", "tanpi": "air.tanpi",
    "sqrt": "llvm.sqrt",  # the LLVM intrinsic every float32 square root prints, at the half width for f16
    "ceil": "llvm.ceil", "trunc": "llvm.trunc", "rint": "llvm.rint", "abs": "llvm.fabs", "floor": "llvm.floor",
}  # fmt: skip

# The C library's precise float functions the host CPU backend calls, by the names krn gives them: float32 is `name` with
# an `f` appended. A name missing here has no C library form that the backend lowers, and is refused.
HOST_LIBM: frozenset[str] = frozenset(
    {
        "exp", "exp2", "exp10", "log", "log2", "log10", "pow", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "floor", "ceil", "trunc", "round", "fabs", "fmod", "sqrt",
        "cbrt", "hypot", "erf", "erfc", "log1p", "expm1", "copysign", "nextafter",
    }
)  # fmt: skip
# `sinpi`, `cospi` and `tanpi` are not among them: no host libm exports them, and the sine of x times a rounded pi is
# not their value at a whole x or a large one, so `krn.math` gives the CPU rows that reduce x first

# The libm functions Metal has for a half too, under the same name
METAL_HALF: frozenset[str] = frozenset(
    {"acos", "asin", "cos", "cosh", "exp", "exp10", "exp2", "log", "log10", "log2", "sin", "sinh", "tanh"}
)
# The libm functions krn takes from NVIDIA's own headers for a half, `h<name>` of `cuda_fp16.h` and `cuda_bf16.h`,
# and from its compiler for a binary128, `__nv_fp128_<name>`: the ones linked and measured so far
NV_HALF: frozenset[str] = frozenset({"exp", "log", "sin", "tanh"})
NV_QUAD: frozenset[str] = frozenset({"exp", "log", "sin", "tanh"})

# The libm names libdevice has no function of, so NVIDIA prints none for them and the operation composes the result
LIBDEVICE_LACKS: frozenset[str] = frozenset({"tanpi"})


def _metal_lowers(name: str) -> frozenset[str]:
    """The vendor that lowers a libm name on Metal: Apple, when `METAL_LIBM` names its precise function."""
    return frozenset({"apple"}) if name in METAL_LIBM else frozenset()


ENTRIES: tuple[Entry, ...] = (
    *_axes("thread.index", "thread inside its block", _ALL_VENDORS, "threadIdx"),
    *_axes("block.index", "block inside the grid", _ALL_VENDORS, "blockIdx"),
    *_axes("block.dim", "threads per block", _ALL_VENDORS, "blockDim"),
    *_axes("grid.dim", "blocks per axis", _ALL_VENDORS, "gridDim"),
    Entry("block.thread_rank", "linear thread rank inside the block", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry("block.num_threads", "threads in the block", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry("grid.block_rank", "linear block rank inside the grid", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry("grid.num_blocks", "blocks in the grid", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry("grid.thread_rank", "global linear thread rank", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("grid",)),
    Entry("grid.num_threads", "threads in the grid", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("gridsize",)),
    Entry("warp.size", "lanes per warp", frozenset({"nv", "amd", "apple", "cpu"}), numba=("warpsize",)),
    Entry("warp.lane", "lane inside the warp", frozenset({"nv", "amd", "apple", "cpu"}), numba=("laneid",)),
    Entry("warp.index", "warp inside the block", frozenset({"nv", "amd", "apple", "cpu"})),
    Entry("block.sync", "barrier for the block", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("syncthreads",), collective=True, impure=True),
    Entry("block.count", "barrier that counts the threads with a true predicate", frozenset({"nv", "amd", "apple", "cpu"}), note="Apple has no counting barrier: each simdgroup's ballot is counted, and the warps' counts are summed through threadgroup memory; the CPU backend does the same with one lane per warp, through the same slots", numba=("syncthreads_count",), collective=True, impure=True),
    Entry("block.all", "barrier that ands a predicate over the block", frozenset({"nv", "amd", "apple", "cpu"}), note="Apple takes it from the warps' counts, as block.count does; the CPU backend takes it the same way", numba=("syncthreads_and",), collective=True, impure=True),
    Entry("block.any", "barrier that ors a predicate over the block", frozenset({"nv", "amd", "apple", "cpu"}), note="Apple takes it from the warps' counts, as block.count does; the CPU backend takes it the same way", numba=("syncthreads_or",), collective=True, impure=True),
    Entry("grid.sync", "barrier for the whole grid", frozenset({"nv", "amd"}), note="needs a cooperative launch with every block resident; Metal and the CPU have no grid barrier", numba=("cg.this_grid", "cg.GridGroup.sync"), collective=True, impure=True, composed=frozenset({"nv", "amd"})),
    *(Entry(f"cluster.{field}.{axis}", f"cluster {field} along {axis}", frozenset({"nv"}), Feature.CLUSTERS, _CLUSTER_NOTE, sm=90, composed=frozenset({"nv"}))
      for field in ("dim_blocks", "block_index") for axis in "xyz"),
    *(Entry(f"cluster.{name}", f"{name} at the cluster barrier", frozenset({"nv"}), Feature.CLUSTERS, _CLUSTER_NOTE, sm=90, collective=True, impure=True, composed=frozenset({"nv"}))
      for name in ("arrive", "wait")),
    Entry("cluster.block_rank", "block rank inside the cluster", frozenset({"nv"}), Feature.CLUSTERS, note=_CLUSTER_NOTE, composed=frozenset({"nv"})),
    Entry("cluster.num_blocks", "blocks inside the cluster", frozenset({"nv"}), Feature.CLUSTERS, note=_CLUSTER_NOTE, composed=frozenset({"nv"})),
    Entry("cluster.sync", "barrier for the cluster", frozenset({"nv"}), Feature.CLUSTERS, note=_CLUSTER_NOTE, collective=True, impure=True, composed=frozenset({"nv"})),
    Entry("thread.fence_block", "order memory for the block", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("threadfence_block",), impure=True),
    Entry("thread.fence_device", "order memory for the device", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("threadfence",), impure=True),
    Entry("thread.fence_system", "order memory across devices and the host", frozenset({"nv", "amd", "apple", "cpu"}), note="Metal has no system scope; the device fence is the strongest", numba=("threadfence_system",), impure=True),
    *(Entry(f"thread.{name}", summary, frozenset({"nv", "amd"}), note="Metal exposes no cycle counter; the host reads time with its own clock", composed=frozenset({"nv"}) if name == "globaltimer" else frozenset())
      for name, summary in (("clock", "low 32 bits of the cycle counter"), ("clock64", "cycle counter"), ("globaltimer", "device timer in nanoseconds"))),
    *(Entry(f"thread.fence_acq_rel_{scope}", f"acquire-release memory fence for {scope}", frozenset({"nv", "amd", "apple", "cpu"}), note="Apple passes the order to air.atomic.fence, and no difference between the orders was observed on the M4; system uses the device fence", impure=True)
      for scope in ("block", "device", "system")),
    Entry("thread.fence_proxy_async", "order generic and async proxy memory accesses", frozenset({"nv"}), sm=90, note="the async proxy fence is an NVIDIA instruction", impure=True),
    *(Entry(f"warp.reduce_{op}", f"{op} reduction over the member lanes of a mask", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True, sm=80, reference=partial(_warp_reduce_reference, op), composed=frozenset({"amd"}))
      for op in ("add", "min", "max", "and", "or", "xor")),
    Entry("warp.sync", "barrier for the lanes of a mask", frozenset({"nv", "amd", "apple"}), Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True, numba=("syncwarp",)),
    Entry("warp.active_mask", "lanes executing now", frozenset({"nv", "amd"}), Feature.WARP_VOTE, f"{_LOCKSTEP}; Metal has no spelling for the NVIDIA lane mask, so pass mask= from warp.ballot(predicate) computed before the branch", collective=True, impure=True, numba=("activemask",)),
    Entry("warp.ballot", "mask of lanes with a true predicate", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True, numba=("ballot_sync",)),
    Entry("warp.all", "predicate true in every lane", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True, numba=("all_sync",)),
    Entry("warp.any", "predicate true in some lane", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True, numba=("any_sync",)),
    Entry("warp.eq", "predicate equal in every lane", frozenset({"nv", "amd", "apple"}), Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True, numba=("eq_sync",)),
    Entry("warp.shfl", "value of another lane", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_SHUFFLE, _LOCKSTEP, collective=True, impure=True, numba=("shfl_sync",)),
    Entry("warp.shfl_up", "value of lane - delta", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_SHUFFLE, _LOCKSTEP, collective=True, impure=True, numba=("shfl_up_sync",)),
    Entry("warp.shfl_down", "value of lane + delta", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_SHUFFLE, _LOCKSTEP, collective=True, impure=True, numba=("shfl_down_sync",)),
    Entry("warp.shfl_xor", "value of lane ^ mask", frozenset({"nv", "amd", "apple", "cpu"}), Feature.WARP_SHUFFLE, _LOCKSTEP, collective=True, impure=True, numba=("shfl_xor_sync",)),
    Entry("warp.match_any", "lanes holding the same bit pattern", frozenset({"nv", "amd"}), Feature.WARP_VOTE, "Apple has no lane-match instruction: match the lanes with a loop of warp shuffles, which is portable", numba=("match_any_sync",), collective=True, impure=True),
    Entry("warp.match_all", "mask when all lanes hold the same bit pattern", frozenset({"nv", "amd"}), Feature.WARP_VOTE, "HIP text comes from the HIP reference and is not compiled; the predicate comes back through a local", numba=("match_all_sync",), collective=True, impure=True),
    *(Entry(f"warp.lanemask_{suffix}", f"lanes {summary} this one", frozenset({"nv", "amd", "apple", "cpu"}), numba=("lanemask_lt",) if suffix == "lt" else ())
      for suffix, summary in (("lt", "below"), ("le", "at or below"), ("eq", "equal to"), ("ge", "at or above"), ("gt", "above"))),
    Entry("popcount", "bits set", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("popc",)),
    Entry("reverse_bits", "bit pattern reversed", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("brev",), composed=frozenset({"intel"})),
    Entry("leading_zeros", "zero bits above the top set bit", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("clz",)),
    Entry("first_set", "lowest set bit counting from 1", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("ffs",)),
    Entry("fma", "fused multiply add", frozenset({"nv", "apple", "cpu"}), numba=("fma", "fp16.hfma"), reference=partial(_math_reference, "fma")),
    Entry("cbrt", "cube root", frozenset({"nv", "amd", "apple", "cpu", "intel"}), composed=frozenset({"apple"}), numba=("cbrt",)),
    Entry("log10", "base 10 logarithm", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("fp16.hlog10",)),
    Entry("exp10", "10 to the power x", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("fp16.hexp10",)),
    Entry("sleep", "suspend the thread", frozenset({"nv", "amd", "cpu"}), sm=70, note="AMD sleeps in units of 64 clocks; the CPU returns at once; Metal has no thread sleep and refuses the call by name", numba=("nanosleep",), impure=True),
    Entry("breakpoint", "stop in the debugger", frozenset({"nv", "amd", "cpu"}), note="Metal has no breakpoint instruction; use the Xcode shader debugger", impure=True),
    Entry("trap", "abort the kernel", frozenset({"nv", "amd", "cpu"}), note="Metal has no trap; a failed assert raises AssertionError through the failure record instead", impure=True),
    Entry("ldexp", "x times 2 to the power n", frozenset({"nv", "amd", "apple", "cpu", "intel"}), reference=partial(_math_reference, "ldexp")),
)  # fmt: skip

_LIBM_ROWS = (
    ("erf", "x: T", "error function"),
    ("erfc", "x: T", "complementary error function"),
    ("erfinv", "x: T", "inverse error function"),
    ("erfcinv", "x: T", "inverse complementary error function"),
    ("erfcx", "x: T", "scaled complementary error function"),
    ("expm1", "x: T", "exponential minus one"),
    ("log1p", "x: T", "logarithm of one plus x"),
    ("rsqrt", "x: T", "reciprocal square root"),
    ("asin", "x: T", "inverse sine"),
    ("acos", "x: T", "inverse cosine"),
    ("atan", "x: T", "inverse tangent"),
    ("atan2", "y: T, x: T", "quadrant-aware inverse tangent"),
    ("hypot", "x: T, y: T", "Euclidean magnitude"),
    ("fmod", "x: T, y: T", "truncated division remainder"),
    ("nextafter", "x: T, y: T", "next representable value toward y"),
)
_BIT_ROWS = (
    ("bfe", "x: T, pos: u32, length: u32 -> T", "u32 i32 u64 i64"),
    ("bfi", "insert: T, base: T, pos: u32, length: u32 -> T", "u32 u64"),
    ("byte_perm", "x: u32, y: u32, selector: u32 -> u32", ""),
    *(
        (name, "lo: u32, hi: u32, shift: u32 -> u32", "")
        for name in ("funnelshift_l", "funnelshift_lc", "funnelshift_r", "funnelshift_rc")
    ),
    ("lop3", "a: u32, b: u32, c: u32, table: const -> u32", ""),
)
# the rows NVIDIA composes from PTX bit instructions; funnelshift is one CUDA intrinsic
_BIT_NV_WRAPPED = ("bfe", "bfi", "lop3", "byte_perm")


COMPOSED_ON_APPLE = frozenset(
    {"erf", "erfc", "expm1", "hypot", "log1p"}
)  # Apple composites (krn.math), no precise Metal form


def _libm_entry(name: str, params: str, summary: str) -> Entry:
    single = name in ("erfinv", "erfcinv", "erfcx")
    apple_composite = name in COMPOSED_ON_APPLE
    lowered = (
        frozenset({"nv", "amd", "cpu"})
        | _metal_lowers(name)
        | (frozenset({"apple"}) if apple_composite else frozenset())
        | (frozenset() if single else frozenset({"intel"}))
    )
    composed = (frozenset({"cpu"}) if single else frozenset()) | (
        frozenset({"apple"}) if apple_composite else frozenset()
    )
    return Entry(
        f"libm.{name}",
        summary,
        lowered,
        signature=sig(f"{params} -> T", T="f32" if single else "f32 f64"),
        reference=partial(_math_reference, name),
        note="Metal uses portable f32 helpers where its library has no function; no Metal double",
        composed=composed,
    )


ENTRIES += (
    *(_libm_entry(*row) for row in _LIBM_ROWS),
    *(Entry(f"libm._{name}", "component of a tuple result", frozenset({"nv", "amd", "apple", "cpu"}), reference=partial(_math_reference, function)) for name, function in (("sin", "sin"), ("cos", "cos"))),
    *(Entry(f"libm._{name}", "component of frexp", frozenset({"nv", "amd", "apple", "cpu"}), reference=partial(_math_reference, name), composed=frozenset({"nv", "amd", "apple", "cpu"}))
      for name in ("frexp_mantissa", "frexp_exponent")),
    Entry("libm.sincos", "sine and cosine", frozenset(), signature=sig("x: T -> T", T="f32 f64"), reference=partial(_math_reference, "sincos"), parts=("libm._sin", "libm._cos")),
    Entry("libm.frexp", "mantissa and signed exponent", frozenset(), signature=sig("x: T -> T", T="f32 f64"), reference=partial(_math_reference, "frexp"), parts=("libm._frexp_mantissa", "libm._frexp_exponent")),
    *(Entry(f"bits.{name}", "PTX bit manipulation semantics", frozenset({"nv", "amd", "apple", "cpu"}),
            signature=sig(signature, T=types), reference=partial(_bit_reference, name),
            note="PRMT sign replication requires inline PTX; CUDA __byte_perm masks selector bits" if name == "byte_perm" else "",
            composed=frozenset({"amd", "apple", "cpu"} | ({"nv"} if name in _BIT_NV_WRAPPED else set())))
      for name, signature, types in _BIT_ROWS),
    *(Entry(f"simd.{name}", "packed integer dot product with wrapping accumulation", _NV_ONLY,
            signature=sig("a: T, b: T, c: T -> T", T="i32 u32"), reference=partial(_dot_reference, name), sm=61)
      for name in ("dp4a", "dp2a_lo", "dp2a_hi")),
    *(Entry(f"simd.{name}{lanes}", "packed lane operation", _NV_ONLY,
            signature=sig("a: u32 -> u32" if name in SIMD_UNARY else "a: u32, b: u32 -> u32"),
            reference=partial(_simd_reference, name, lanes),
            note="CUDA signed averages round ties away from zero; unsigned averages round up" if name in ("vavgs", "vavgu") else "")
      for name in _SIMD_NAMES for lanes in (2, 4)),
)  # fmt: skip

_VIDEO_NOTE = (
    "NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target"
)
_VIDEO_TERNARY = tuple(
    f"{core}_{shape}{relu}"
    for core in ("viaddmax", "viaddmin", "vimax3", "vimin3")
    for shape in ("s16x2", "u16x2", "s32", "u32")
    for relu in (("", "_relu") if shape in ("s16x2", "s32") else ("",))
)  # fmt: skip
_VIDEO_BINARY = tuple(f"{core}_{shape}_relu" for core in ("vimax", "vimin") for shape in ("s16x2", "s32"))
_VIDEO_PREDICATE = tuple(
    f"{core}_{shape}" for core in ("vibmax", "vibmin") for shape in ("s16x2", "s32", "u16x2", "u32")
)
_VIDEO_SAD = ("vsads2", "vsads4", "vsadu2", "vsadu4")
_VIDEO_LANES = re.compile(r"_(?P<sign>[su])(?P<width>16x2|32)")


def _video_shape(name: str) -> tuple[bool, int, int]:
    """Signedness, lane width and lane count of a `__vi*` name: `s16x2` is two signed halfwords, `u32` one word."""
    match = _VIDEO_LANES.search(name)
    assert match is not None
    halves = match["width"] == "16x2"
    return match["sign"] == "s", 16 if halves else 32, 2 if halves else 1


def _video_reference(name: str, *values: int, bits: int, kind: str) -> int:
    """One `__vi*` value: each lane computes the function (a sum wraps to its lane), then relu clamps at zero."""
    signed, width, lanes = _video_shape(name)
    mask = (1 << width) - 1
    result = 0
    for lane in range(lanes):
        a, b, c = (_signed_lane(v >> (lane * width), width, signed) for v in (*values, 0)[:3])
        match name.split("_", 1)[0]:
            case "viaddmax":
                value = max(_signed_lane(a + b, width, signed), c)
            case "viaddmin":
                value = min(_signed_lane(a + b, width, signed), c)
            case "vimax3":
                value = max(a, b, c)
            case "vimin3":
                value = min(a, b, c)
            case "vimax" | "vibmax":
                value = max(a, b)
            case _:
                value = min(a, b)
        if name.endswith("_relu"):
            value = max(value, 0)
        result |= (value & mask) << (lane * width)
    return result


def _signed_lane(value: int, width: int, signed: bool) -> int:
    """A lane value wrapped to its width, read as signed when the lane is signed."""
    wrapped = value & ((1 << width) - 1)
    return _signed(wrapped, width) if signed else wrapped


def _video_predicate(name: str, lane: int, a: int, b: int, *, bits: int, kind: str) -> int:
    """The predicate of one lane: a >= b for max, a <= b for min, with the lanes read as the name's signedness."""
    signed, width, _ = _video_shape(name)
    x = _signed_lane(a >> (lane * width), width, signed)
    y = _signed_lane(b >> (lane * width), width, signed)
    return int(x >= y if name.startswith("vibmax") else x <= y)


def _sad_reference(name: str, a: int, b: int, *, bits: int, kind: str) -> int:
    """The sum of the absolute lane differences, unsigned: vsads2 and vsads4 read signed lanes, vsadu2 and vsadu4 unsigned."""
    lanes = int(name[-1])
    width, signed = 32 // lanes, name.startswith("vsads")
    return sum(
        abs(_signed_lane(a >> (lane * width), width, signed) - _signed_lane(b >> (lane * width), width, signed))
        for lane in range(lanes)
    )


def _video_signature(name: str, arity: int) -> Signature:
    """`a: T, b: T` or `a: T, b: T, c: T` with T the operand type of the name: i32 for `s32`, u32 otherwise."""
    operands = ", ".join(f"{letter}: T" for letter in "abc"[:arity])
    return sig(f"{operands} -> T", T="i32" if "_s32" in name else "u32")


def _video_parts(name: str) -> tuple[str, ...]:
    """The results of a predicated call: the value, then one predicate per halfword, or the single predicate."""
    return ("value", "pred_hi", "pred_lo") if name.endswith("16x2") else ("value", "pred")


def _video_part(name: str, part: str) -> Entry:
    """One result of a predicated call. The predicate of the high halfword compares lane 1, the others lane 0."""
    reference = (
        partial(_video_reference, name) if part == "value" else partial(_video_predicate, name, int(part == "pred_hi"))
    )
    return Entry(
        f"simd.{name}.{part}",
        "component of a predicated video SIMD result",
        frozenset({"nv"}),
        reference=reference,
        note=_VIDEO_NOTE,
        composed=frozenset({"nv"}),
    )


_VIDEO_ROWS = (
    *(
        Entry(
            f"simd.{name}",
            "video SIMD: max or min of the sums and a third operand, per lane",
            frozenset({"nv"}),
            signature=_video_signature(name, 3),
            reference=partial(_video_reference, name),
            note=_VIDEO_NOTE,
        )
        for name in _VIDEO_TERNARY
    ),
    *(
        Entry(
            f"simd.{name}",
            "video SIMD: max or min of two operands, then clamped at zero, per lane",
            frozenset({"nv"}),
            signature=_video_signature(name, 2),
            reference=partial(_video_reference, name),
            note=_VIDEO_NOTE,
        )
        for name in _VIDEO_BINARY
    ),
    *(
        Entry(
            f"simd.{name}",
            "video SIMD: max or min of two operands, with the comparison of each lane as predicates",
            frozenset(),
            signature=_video_signature(name, 2),
            parts=tuple(f"simd.{name}.{part}" for part in _video_parts(name)),
            note=_VIDEO_NOTE,
        )
        for name in _VIDEO_PREDICATE
    ),
    *(_video_part(name, part) for name in _VIDEO_PREDICATE for part in _video_parts(name)),
    *(
        Entry(
            f"simd.{name}",
            "sum of the absolute differences of the lanes, one unsigned result",
            frozenset({"nv"}),
            signature=sig("a: u32, b: u32 -> u32"),
            reference=partial(_sad_reference, name),
            note="NVIDIA SIMD instruction; no other target has it",
        )
        for name in _VIDEO_SAD
    ),
)
ENTRIES += _VIDEO_ROWS

_PACKED_ROWS = (
    ("add", "a: u32, b: u32 -> u32"),
    ("sub", "a: u32, b: u32 -> u32"),
    ("mul", "a: u32, b: u32 -> u32"),
    ("fma", "a: u32, b: u32, c: u32 -> u32"),
    ("min", "a: u32, b: u32 -> u32"),
    ("max", "a: u32, b: u32 -> u32"),
    ("neg", "a: u32 -> u32"),
    ("abs", "a: u32 -> u32"),
    ("pack", "lo: f32, hi: f32 -> u32"),
    ("low", "x: u32 -> f32"),
    ("high", "x: u32 -> f32"),
)


ENTRIES += tuple(
    Entry(f"{module}.{name}", "packed pair with round-to-nearest-even arithmetic", frozenset({"nv", "amd", "apple", "cpu"}), signature=sig(signature), reference=partial(_packed_reference, name, bf), sm=80, composed=frozenset({"amd", "apple", "cpu"}))
    for module, bf in (("half2", False), ("bfloat162", True))
    for name, signature in _PACKED_ROWS
)  # fmt: skip

# The atomics the Intel backend lowers to one built-in on block scope; INC and DEC have none there.
INTEL_BLOCK_ATOMICS = frozenset(
    {
        AtomicOp.ADD,
        AtomicOp.SUB,
        AtomicOp.AND,
        AtomicOp.OR,
        AtomicOp.XOR,
        AtomicOp.EXCH,
        AtomicOp.MAX,
        AtomicOp.MIN,
        AtomicOp.CAS,
    }
)

ENTRIES += tuple(
    Entry(f"atomic_{scope}.{op}" + ("_" if op in (AtomicOp.AND, AtomicOp.OR) else ""), f"{scope}-scope atomic {op}, returning the old value", frozenset(({"nv", "amd"} if scope == "system" else {"nv", "amd", "apple", "cpu"}) | ({"intel"} if scope == "block" and op in INTEL_BLOCK_ATOMICS else set())), signature=sig("target: out T, " + ("expected: T, value: T" if op is AtomicOp.CAS else "limit: T" if op in (AtomicOp.INC, AtomicOp.DEC) else "value: T") + " -> T", T=" ".join(sorted(OPERANDS[op]))), atomic=(op, scope), impure=True, note="Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence)")
    for scope in ("block", "system") for op in AtomicOp
)  # fmt: skip


def _cache_reference(x: Number, *, bits: int, kind: str) -> Number:
    return x


# The Metal and host printers refuse these hints by name, so neither lowers them (probed on apple_m4 and neon,
# 2026-11-13); ldca and stwb are the two both lower, and the prefetches are no-ops on both. The row stays on nv and amd.
_METAL_AND_HOST_REFUSE_CACHE_HINT = frozenset({"ldg", "ldcg", "ldcs", "ldlu", "ldcv", "stcg", "stcs", "stwt"})


def _cache_lowered(name: str) -> frozenset[str]:
    if name in _METAL_AND_HOST_REFUSE_CACHE_HINT:
        return frozenset({"nv", "amd"})
    return frozenset({"nv", "amd", "apple", "cpu"})


ENTRIES += (
    *(Entry(f"cache.{name}", f"{name} load hint", _cache_lowered(name), signature=sig("x: ref T -> T", T="i32 u32 i64 u64 f32 f64"), reference=_cache_reference, note="a cache hint never changes the value; non-NVIDIA backends may use a plain load")
      for name in ("ldg", "ldcg", "ldca", "ldcs", "ldlu", "ldcv")),
    *(Entry(f"cache.{name}", f"{name} store hint", _cache_lowered(name), signature=sig("x: out T, value: T -> None", T="i32 u32 i64 u64 f32 f64"), note="a cache hint never changes the value; non-NVIDIA backends may use a plain store", impure=True)
      for name in ("stcg", "stcs", "stwb", "stwt")),
    *(Entry(f"cache.prefetch_l{level}", f"prefetch to L{level} cache hint", frozenset({"nv", "amd", "apple", "cpu"}), signature=sig("x: ref T -> None", T="i32 u32 i64 u64 f32 f64"), note="no-op on apple and cpu: prefetch is a hint; AMD also uses a no-op", composed=frozenset({"nv"}))
      for level in (1, 2)),
)  # fmt: skip

ENTRIES += (
    Entry("async_copy.copy", "copy 1, 2, or 4 elements from global to block-shared memory", frozenset({"nv", "amd", "apple", "cpu"}), sm=80, signature=sig("dst: out shared T, src: ref global T, count: const -> None", T="i32 u32 f32"), note="other backends copy synchronously; reading the destination requires wait", composed=frozenset({"nv", "amd", "apple", "cpu"}), impure=True),
    Entry("async_copy.commit", "commit the calling thread's async copy group", frozenset({"nv", "amd", "apple", "cpu"}), sm=80, signature=sig(" -> None"), note="a synchronous copy needs no commit", impure=True),
    Entry("async_copy.wait", "wait until at most pending groups remain", frozenset({"nv", "amd", "apple", "cpu"}), sm=80, signature=sig("pending: const -> None"), note="pending is 0 through 7; a synchronous copy needs no wait", composed=frozenset({"nv"}), impure=True),
)  # fmt: skip

_MBARRIER_NOTE = "NVIDIA only; a shared mbarrier init and arrive are sm_80 instructions and up"
_TX_NOTE = "NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions"
ENTRIES += (
    Entry("mbarrier.init", "initialize a shared transaction barrier", frozenset({"nv"}), signature=sig("bar: out shared u64, count: u32 -> None"), sm=80, note=_MBARRIER_NOTE, composed=frozenset({"nv"}), impure=True),
    Entry("mbarrier.arrive", "arrive at a shared transaction barrier", frozenset({"nv"}), signature=sig("bar: out shared u64 -> token"), sm=80, note=_MBARRIER_NOTE, composed=frozenset({"nv"}), impure=True),
    Entry("mbarrier.arrive_expect_tx", "arrive and expect bytes of transaction completion", frozenset({"nv"}), signature=sig("bar: out shared u64, bytes: u32 -> token"), sm=90, note=_TX_NOTE, composed=frozenset({"nv"}), impure=True),
    Entry("mbarrier.wait", "wait for the phase an arrival token belongs to, trapping after a bounded number of attempts", frozenset({"nv"}), signature=sig("bar: ref shared u64, token: token -> None"), sm=90, note=_TX_NOTE, collective=True, impure=True, composed=frozenset({"nv"})),
    Entry("mbarrier.wait_parity", "wait for a barrier phase, trapping after a bounded number of attempts", frozenset({"nv"}), signature=sig("bar: ref shared u64, parity: u32 -> None"), sm=90, note=_TX_NOTE, collective=True, impure=True, composed=frozenset({"nv"})),
    Entry("bulk.copy", "copy a multiple of 16 bytes to shared memory with transaction completion", frozenset({"nv"}), signature=sig("dst: out shared T, src: ref global T, nbytes: u32, bar: out shared u64 -> None", T="i32 u32 f32"), sm=90, note=_TX_NOTE, composed=frozenset({"nv"}), impure=True),
    Entry("bulk.store", "copy a multiple of 16 bytes from shared memory to global memory, complete before the thread goes on", frozenset({"nv"}), signature=sig("dst: out global T, src: ref shared T, nbytes: u32 -> None", T="i32 u32 f32"), sm=90, note=_TX_NOTE, composed=frozenset({"nv"}), impure=True),
    Entry("dsmem.load", "load from the shared memory of a cluster block", frozenset({"nv"}), Feature.CLUSTERS, _CLUSTER_NOTE, signature=sig("x: ref shared T, rank: u32 -> T", T="i32 u32 f32"), sm=90, composed=frozenset({"nv"})),
    Entry("dsmem.store", "store to the shared memory of a cluster block", frozenset({"nv"}), Feature.CLUSTERS, _CLUSTER_NOTE, signature=sig("x: out shared T, rank: u32, value: T -> None", T="i32 u32 f32"), sm=90, composed=frozenset({"nv"}), impure=True),
)  # fmt: skip


def _round_binary32(value: Fraction, mode: str, negative: bool, *, square_root: bool = False) -> float:
    """Round a positive rational (or its square root) on the binary32 lattice using integers."""
    sign = 0x80000000 if negative else 0
    if not value:
        return _bits_float(sign)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    if square_root:
        exponent //= 2
    quantum = Fraction(2) ** (min(127, max(-126, exponent)) - 23)
    scaled = value / (quantum * quantum if square_root else quantum)
    lower = (
        math.isqrt(scaled.numerator // scaled.denominator) if square_root else scaled.numerator // scaled.denominator
    )
    if lower >= 1 << 24:
        # The hypothetical next lattice point is 2**128; its midpoint with FLT_MAX is the RN overflow threshold.
        nearest_overflows = value >= (1 << 128) - (1 << 103)
        infinite = nearest_overflows if mode == "rn" else mode == ("rd" if negative else "ru")
        return _bits_float(sign | (0x7F800000 if infinite else 0x7F7FFFFF))
    exact = scaled == lower * lower if square_root else scaled == lower
    if mode == "rn":
        difference = (
            4 * scaled.numerator - scaled.denominator * (2 * lower + 1) ** 2
            if square_root
            else 2 * (scaled.numerator - lower * scaled.denominator) - scaled.denominator
        )
        up = difference > 0 or (difference == 0 and bool(lower & 1))
    else:
        up = not exact and mode == ("rd" if negative else "ru")
    word = _float_bits(float(lower * quantum)) + int(up)
    return _bits_float(sign | word)


def _rounded_reference(op: str, mode: str, *values: Number, bits: int, kind: str) -> float:
    operands = [float(v) for v in values]
    x = operands[0]
    signs = [math.copysign(1, v) < 0 for v in operands]
    if any(math.isnan(v) for v in operands):
        return math.nan
    if op == "sqrt":
        return (
            _round_binary32(Fraction(x), mode, signs[0], square_root=True)
            if x >= 0 and math.isfinite(x)
            else math.inf
            if x > 0
            else math.nan
        )
    if op == "rcp" and (x == 0 or math.isinf(x)):
        return math.copysign(math.inf if x == 0 else 0.0, x)
    if op == "div" and operands[1] == 0:
        return math.copysign(math.inf, -1 if signs[0] != signs[1] else 1) if x else math.nan
    if not all(math.isfinite(v) for v in operands):
        match op:
            case "add":
                return x + operands[1]
            case "mul":
                return x * operands[1]
            case "div":
                return x / operands[1]
            case "fma":
                try:
                    return math.fma(*operands)
                except ValueError:
                    return math.nan
    fractions = [Fraction(v) for v in operands]
    match op:
        case "add":
            value = fractions[0] + fractions[1]
            negative_zero = signs[0] if x == operands[1] == 0 and signs[0] == signs[1] else mode == "rd"
        case "mul":
            value = fractions[0] * fractions[1]
            negative_zero = signs[0] != signs[1]
        case "div":
            value = fractions[0] / fractions[1]
            negative_zero = signs[0] != signs[1]
        case "rcp":
            value, negative_zero = 1 / fractions[0], signs[0]
        case "fma":
            product = fractions[0] * fractions[1]
            value = product + fractions[2]
            product_sign = signs[0] != signs[1]
            negative_zero = product_sign if product == fractions[2] == 0 and product_sign == signs[2] else mode == "rd"
        case _:
            raise ValueError(f"unknown rounded operation {op}")
    return _round_binary32(abs(value), mode, value < 0 if value else negative_zero)


ENTRIES += tuple(
    Entry(f"rounded.{op}_{mode}", f"binary32 {op} rounded {description}", frozenset({"nv"}), signature=sig(", ".join(f"{p}: f32" for p in params) + " -> f32"), reference=partial(_rounded_reference, op, mode), note="directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere")
    for op, params in (
        ("add", ("x", "y")), ("mul", ("x", "y")), ("div", ("x", "y")),
        ("fma", ("x", "y", "z")), ("sqrt", ("x",)), ("rcp", ("x",)),
    )
    for mode, description in (("rn", "to nearest even"), ("rz", "toward zero"), ("ru", "up"), ("rd", "down"))
)  # fmt: skip

BY_NAME = {entry.name: entry for entry in ENTRIES}
FUNCTIONS: dict[str, Entry] = {entry.name: entry for entry in ENTRIES if entry.signature is not None}

OPERATORS: dict[str, str] = {
    # the numba-cuda-mlir names that are plain Python in this language, and what to write instead
    "shared.array": "shared_array(dtype, size)",
    "local.array": "local_array(dtype, size)",
    "const.array_like": "constant(values)",
    "selp": "`a if condition else b`",
    **{f"atomic.{op.value if op.value not in ('and', 'or') else op.value + '_'}": f"atomic.{op.value}" for op in AtomicOp},
    **{
        f"fp16.h{name}": f"the operator or function on an f16 value: {how}"
        for name, how in {
            "add": "a + b", "sub": "a - b", "mul": "a * b", "div": "a / b", "neg": "-a", "abs": "abs(a)",
            "sin": "math.sin(a)", "cos": "math.cos(a)", "log": "math.log(a)", "log2": "math.log2(a)",
            "exp": "math.exp(a)", "exp2": "math.exp2(a)", "floor": "math.floor(a)", "ceil": "math.ceil(a)",
            "sqrt": "math.sqrt(a)", "rsqrt": "math.rsqrt(a)", "rcp": "math.recip(a)", "rint": "round(a)",
            "eq": "a == b", "ne": "a != b", "gt": "a > b",
            "ge": "a >= b", "lt": "a < b", "le": "a <= b", "max": "max(a, b)", "min": "min(a, b)",
        }.items()
    },
    "is_float16_supported": "`targets.Dtype.F16 in target.storage`",
}  # fmt: skip

NUMBA_CUDA_MLIR: tuple[str, ...] = (
    "threadIdx", "blockIdx", "blockDim", "gridDim", "laneid", "warpsize", "grid", "gridsize",
    "shared.array", "local.array", "const.array_like",
    "atomic.add", "atomic.sub", "atomic.and_", "atomic.or_", "atomic.xor", "atomic.exch", "atomic.inc", "atomic.dec",
    "atomic.max", "atomic.cas",
    "syncthreads", "syncthreads_count", "syncthreads_and", "syncthreads_or",
    "cg.this_grid", "cg.GridGroup.sync", "threadfence", "threadfence_block", "threadfence_system",
    "syncwarp", "all_sync", "any_sync", "eq_sync", "ballot_sync", "shfl_sync", "shfl_up_sync", "shfl_down_sync",
    "shfl_xor_sync", "match_any_sync", "match_all_sync", "activemask", "lanemask_lt",
    "popc", "brev", "clz", "ffs", "fma", "cbrt", "selp", "nanosleep", "is_float16_supported",
    *(f"fp16.h{name}" for name in (
        "fma", "add", "sub", "mul", "div", "neg", "abs", "sin", "cos", "log", "log10", "log2", "exp", "exp10", "exp2",
        "floor", "ceil", "sqrt", "rsqrt", "rcp", "rint", "trunc", "eq", "ne", "gt", "ge", "lt", "le", "max", "min",
    )),
)  # fmt: skip


def covered() -> set[str]:
    """The numba-cuda-mlir names this vocabulary has an answer for: an entry of the catalog or a plain-Python form."""
    axes = ("threadIdx", "blockIdx", "blockDim", "gridDim")
    named = {name.split(".")[0] if name.startswith(axes) else name for entry in ENTRIES for name in entry.numba}
    return named | set(OPERATORS)


def missing() -> list[str]:
    """The names of numba-cuda-mlir without an answer. The tests keep this empty."""
    have = covered()
    return [name for name in NUMBA_CUDA_MLIR if name not in have]
