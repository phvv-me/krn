"""NVIDIA's half precision functions, printed as the CUDA headers define them.

The half functions of the CUDA Math API (`hexp`, `hlog`, `hsqrt` and the rest:
https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html) are inline
functions of `cuda_fp16.hpp`, and of `cuda_bf16.hpp` for `bfloat16`. libdevice has none of them. Each converts its
operand to `f32`, runs one approximate `f32` instruction, converts back with one rounding to nearest, and for `f16`
adds one unit to the result at a few operands the header lists, where that route would round the other way.

A recipe here is one such function read from the headers of CUDA 13, and `printed` writes its instructions, so a half
function of `krn.math` on an NVIDIA device is NVIDIA's own definition. The `f32` inside is the vendor's.
"""

import struct

from krn._internals.dataclass import value
from krn.compiler.dtypes import BF16, F16, F32, Dtype

from .function import Function
from .literal import Literal

FLOAT = "float"


@value
class Recipe:
    """One half function of the CUDA headers: what happens to the operand, as an `f32`, around one instruction."""

    core: str  # the approximate f32 instruction, as the NVVM intrinsic `llvm.nvvm.<core>.f` names it
    scale: int | None = None  # the bits of the f32 the operand is multiplied by before the instruction
    fused: bool = False  # the scaling is `fma.rn.f32 f, f, C, -0.0` and not a product
    after: int | None = None  # the bits of the f32 the instruction's result is multiplied by
    lift: int | None = None  # the bits of the f32 ULP of `f + f * ULP`, one fused operation
    cases: tuple[tuple[int, int], ...] = ()  # the bits of a half, and of the half added to the result where it is met
    on_result: bool = False  # a case is met by the rounded result and not by the operand
    replaced: tuple[tuple[int, int], ...] = ()  # the bits of an operand, and of the result the header gives it


# cuda_fp16.hpp: hexp, hexp2, hexp10, hlog, hlog2, hlog10, and the casts hsqrt, hrsqrt and hrcp
HALF = {
    "exp": Recipe(
        core="ex2.approx.ftz",
        scale=0x3FB8AA3B,
        fused=True,
        cases=((0x1F79, 0x9400), (0x25CF, 0x9400), (0xC13B, 0x0400), (0xC1EF, 0x0200)),
    ),
    "exp2": Recipe(core="ex2.approx.ftz", lift=0x33800000),
    "exp10": Recipe(
        core="ex2.approx.ftz",
        scale=0x40549A78,
        fused=True,
        cases=((0x34DE, 0x9800), (0x9766, 0x9000), (0x9972, 0x1000), (0xA5C4, 0x1000), (0xBF0A, 0x8100)),
    ),
    "log": Recipe(
        core="lg2.approx.ftz",
        after=0x3F317218,
        cases=((0x160D, 0x9C00), (0x3BFE, 0x8010), (0x3C0B, 0x8080), (0x6051, 0x1C00)),
    ),
    "log2": Recipe(core="lg2.approx.ftz", cases=((0xA2E2, 0x8080), (0xBF46, 0x9400)), on_result=True),
    "log10": Recipe(
        core="lg2.approx.ftz",
        after=0x3E9A209B,
        cases=((0x338F, 0x1000), (0x33F8, 0x9000), (0x57E1, 0x9800), (0x719D, 0x9C00)),
    ),
    "sqrt": Recipe(core="sqrt.approx.ftz"),
    "rsqrt": Recipe(core="rsqrt.approx.ftz"),
    "recip": Recipe(core="rcp.approx.ftz"),
}
# cuda_bf16.hpp: hexp, hexp2, hexp10, hlog, hlog2, hlog10, hsqrt, hrsqrt and hrcp
BRAIN = {
    "exp": Recipe(core="ex2.approx", scale=0x3FB8AA3C),
    "exp2": Recipe(core="ex2.approx"),
    "exp10": Recipe(core="ex2.approx", scale=0x40549A78, replaced=((0xBC95, 0x3F75),)),
    "log": Recipe(core="lg2.approx", after=0x3F317218),
    "log2": Recipe(core="lg2.approx"),
    "log10": Recipe(core="lg2.approx", after=0x3E9A209B),
    "sqrt": Recipe(core="sqrt.approx"),
    "rsqrt": Recipe(core="rsqrt.approx"),
    "recip": Recipe(core="rcp.approx"),
}
RECIPES = {F16: HALF, BF16: BRAIN}


def recipe(name: str, dtype: Dtype) -> Recipe | None:
    """The header's definition of the libm function `name` for the half type `dtype`, or None where it has none."""
    return RECIPES.get(dtype, {}).get(name)


def _single(bits: int) -> str:
    """The literal of the f32 whose bits are `bits`."""
    return Literal.of(struct.unpack("<f", struct.pack("<I", bits))[0], F32)


def _half(llvm_type: str, bits: int) -> str:
    """The literal of the half of `llvm_type` whose bits are `bits`, which LLVM writes by its bits."""
    return f"0x{'R' if llvm_type == 'bfloat' else 'H'}{bits:04X}"


def printed(function: Function, found: Recipe, llvm_type: str, operand: str) -> str:
    """Write the instructions of `found` for `operand` of the half type `llvm_type` and return the result's name."""
    wide = function.compute(f"fpext {llvm_type} {operand} to {FLOAT}")
    if found.scale is not None and found.fused:
        wide = function.call("llvm.fma.f32", FLOAT, (wide, _single(found.scale), "-0.0"))
    elif found.scale is not None:
        wide = function.compute(f"fmul {FLOAT} {wide}, {_single(found.scale)}")
    wide = function.call(f"llvm.nvvm.{found.core}.f", FLOAT, (wide,))
    if found.after is not None:
        wide = function.compute(f"fmul {FLOAT} {wide}, {_single(found.after)}")
    if found.lift is not None:
        wide = function.call("llvm.fma.f32", FLOAT, (wide, _single(found.lift), wide))
    result = function.compute(f"fptrunc {FLOAT} {wide} to {llvm_type}")
    for met, step in found.cases:
        probe = result if found.on_result else operand
        hit = function.compute(f"fcmp oeq {llvm_type} {probe}, {_half(llvm_type, met)}")
        stepped = function.compute(f"fadd {llvm_type} {result}, {_half(llvm_type, step)}")
        result = function.compute(f"select i1 {hit}, {llvm_type} {stepped}, {llvm_type} {result}")
    for met, given in found.replaced:
        hit = function.compute(f"fcmp oeq {llvm_type} {operand}, {_half(llvm_type, met)}")
        result = function.compute(f"select i1 {hit}, {llvm_type} {_half(llvm_type, given)}, {llvm_type} {result}")
    return result
