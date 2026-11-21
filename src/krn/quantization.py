"""Block-scaled and narrow number formats: element types, their packing, and where their scales sit.

A `Format` is one element type of the family. `elem` says what each code means, `storage` how codes pack into bytes, and
`placement` where the scales the hardware reads beside the codes sit. A plain format carries no scale (`Plain16`,
`Int4`); a `BlockFormat` adds one scale per block along the last axis (`MXFP4`, `NVFP4`, `MXFP8` and the DeepSeek fp8
recipe). Each fact is stated once, on its class. The standard names are canonical; `mx4`, `mx8` and `nv4` are the same
objects under token-compact spellings.

Fixed-function hardware adapters stay with the backends. Vendor names (torch dtypes, ml_dtypes, PTX types, MLX modes)
belong to the lowering registry. FloatFormat decodes every code of the torch float8 dtypes and of the ml_dtypes float4,
float6, float8 and bfloat16 types (checked exhaustively in the format lane, see notes/training-formats.md).

QMatrix holds the packed codes and scales of a matrix, and QTile, the block-scaled tile, is planned (#quant-block); both
are frontend types, reached from here on first use, because the frontend imports this module through the device facts,
so a load-time import would be a cycle. `quantize` and `dequantize` (MX) and `quantize_nvfp4` and `dequantize_nvfp4`
(NVFP4) turn a float vector into codes and scales inside a kernel and back, on whole tensors, and live in
`krn.frontend.block_scaling` for the same reason.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum, auto
from functools import cached_property
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar

from krn._internals.dataclass import Record

if TYPE_CHECKING:
    from krn.frontend.block_scaling import dequantize as dequantize
    from krn.frontend.block_scaling import dequantize_nvfp4 as dequantize_nvfp4
    from krn.frontend.block_scaling import quantize as quantize
    from krn.frontend.block_scaling import quantize_nvfp4 as quantize_nvfp4
    from krn.frontend.kernel import Kernel
    from krn.frontend.memory import QMatrix as QMatrix
    from krn.frontend.memory import QTile as QTile


class Special(StrEnum):
    IEEE = auto()  # all-ones exponent is inf (m=0) or NaN: fp32, fp16, bf16, e5m2, e4m3
    FN = auto()  # finite, only the all-ones pattern is NaN: e4m3fn
    FNUZ = auto()  # finite, NaN is 0b1000_0000, no negative zero, bias+1: e4m3fnuz, e5m2fnuz
    FNU = auto()  # unsigned finite, only all-ones is NaN: e8m0fnu, ue5m3
    NONE = auto()  # every code is a number: e2m1fn, e2m3fn, e3m2fn


class Storage(StrEnum):
    BYTE = auto()  # one code per uint8 (ml_dtypes, torch float8)
    X2 = auto()  # two 4-bit codes per uint8, low nibble first (torch float4_e2m1fn_x2, triton fp4, Int4)


class ScalePlacement(StrEnum):
    NONE = auto()  # no scale: the codes are the values
    SWIZZLED = auto()  # a separate tensor the matrix unit reads in its block-scaled product (mma.block_scale)
    PARTIAL_SUMS = auto()  # a coarse float32 scale, applied to the partial sums outside the unit


@dataclass(frozen=True)
class FloatFormat:
    exp_bits: int
    man_bits: int
    signed: bool = True
    special: Special = Special.IEEE
    bias: int | None = None  # None: 2^(e-1)-1, plus 1 for FNUZ
    subnormals: bool = True  # False only for E8M0, where exponent field 0 is 2^-bias, not zero

    @property
    def bits(self) -> int:
        return int(self.signed) + self.exp_bits + self.man_bits

    @property
    def exp_bias(self) -> int:
        if self.bias is not None:
            return self.bias
        return 2 ** (self.exp_bits - 1) - 1 + (self.special is Special.FNUZ)

    def decode(self, code: int) -> float:
        man = code & ((1 << self.man_bits) - 1)
        exp = (code >> self.man_bits) & ((1 << self.exp_bits) - 1)
        neg = self.signed and bool(code >> (self.man_bits + self.exp_bits))
        top = (1 << self.exp_bits) - 1
        sign = -1.0 if neg else 1.0
        match self.special:
            case Special.IEEE if exp == top:
                return math.nan if man else sign * math.inf
            case Special.FN | Special.FNU if exp == top and man == (1 << self.man_bits) - 1:
                return math.nan
            case Special.FNUZ if code == 1 << (self.bits - 1):
                return math.nan
            case _:
                pass
        if exp == 0 and self.subnormals:
            return sign * man * 2.0 ** (1 - self.exp_bias - self.man_bits)
        return sign * (1 + man / (1 << self.man_bits)) * 2.0 ** (exp - self.exp_bias)

    @cached_property
    def table(self) -> tuple[float, ...]:
        return tuple(self.decode(code) for code in range(1 << self.bits))

    @property
    def max(self) -> float:
        return max(v for v in self.table if math.isfinite(v))


@dataclass(frozen=True)
class IntFormat:
    bits: int
    signed: bool = True


E5M2 = FloatFormat(5, 2)
E4M3 = FloatFormat(4, 3)
E4M3FN = FloatFormat(4, 3, special=Special.FN)
E4M3FNUZ = FloatFormat(4, 3, special=Special.FNUZ)  # the fp8 of AMD gfx942, the Sirius MI300A
E5M2FNUZ = FloatFormat(5, 2, special=Special.FNUZ)
E8M0 = FloatFormat(8, 0, signed=False, special=Special.FNU, bias=127, subnormals=False)
UE5M3 = FloatFormat(5, 3, signed=False, special=Special.FNU)
E2M1 = FloatFormat(2, 1, special=Special.NONE)
E2M3 = FloatFormat(2, 3, special=Special.NONE)
E3M2 = FloatFormat(3, 2, special=Special.NONE)
FP32 = FloatFormat(8, 23)
BF16 = FloatFormat(8, 7)
FP16 = FloatFormat(5, 10)


class Format(Record, ABC):
    """An element type: `elem` is what a code means, `storage` how codes pack, and `placement` where the hardware reads
    the scales beside them. `bits_per_value` is what one value costs in storage, its scale's share included."""

    name: ClassVar[str]
    elem: FloatFormat | IntFormat
    storage: Storage = Storage.BYTE

    @cached_property
    def bits_per_value(self) -> float:
        return self.elem.bits

    @property
    @abstractmethod
    def placement(self) -> ScalePlacement:
        """Where the scales the hardware reads sit beside the codes."""


class Plain(Format):
    """An unscaled element format: the codes are the values, so no scale sits beside them."""

    @cached_property
    def placement(self) -> ScalePlacement:
        return ScalePlacement.NONE


class Int4(Plain):
    """Signed 4-bit integers, two to a byte, low nibble first."""

    name: ClassVar[str] = "int4"
    elem: IntFormat = IntFormat(4)
    storage: Storage = Storage.X2


class Plain16(Plain):
    """Unscaled float16 stored as is: the last rung of every ladder."""

    name: ClassVar[str] = "fp16"
    elem: FloatFormat = FP16


class PlainBF16(Plain):
    name: ClassVar[str] = "bf16"
    elem: FloatFormat = BF16


class Plain32(Plain):
    """Unscaled float32: the rung every target multiplies natively, so a ladder that ends here always resolves."""

    name: ClassVar[str] = "fp32"
    elem: FloatFormat = FP32


class BlockFormat(Format):
    """Element format, scale format and block shape: one scale per `block` values along the last axis, held in a second
    tensor beside the codes. `block=(1, 32)` scales 32 values along K.

    A block of 32 or fewer is applied inside the matrix unit (SWIZZLED). The unit reads its scales in 128 x 4 tiles of
    512 bytes laid out as 32 x 4 x 4, so the scale of row m and block k sits at (m % 32) * 16 + (m // 32) * 4 + k in its
    tile (the SFA layout of CUTLASS's block-scaled GEMM). A wider block, such as the float32 scale per 1 x 128 of the
    DeepSeek recipe, is applied to the partial sums outside the unit (PARTIAL_SUMS).
    """

    scale: FloatFormat
    block: tuple[int, int]
    tensor_scale: FloatFormat | None = None

    @cached_property
    def bits_per_value(self) -> float:
        """Element bits plus the scale's share of its block; a tensor scale covers a whole tensor and is not counted."""
        return self.elem.bits + self.scale.bits / (self.block[0] * self.block[1])

    @cached_property
    def placement(self) -> ScalePlacement:
        return ScalePlacement.SWIZZLED if self.block[1] <= 32 else ScalePlacement.PARTIAL_SUMS


class MXFP4(BlockFormat):
    name: ClassVar[str] = "mxfp4"
    elem: FloatFormat = E2M1
    scale: FloatFormat = E8M0
    block: tuple[int, int] = (1, 32)
    storage: Storage = Storage.X2


class MXFP8(BlockFormat):
    name: ClassVar[str] = "mxfp8"
    elem: FloatFormat = E4M3FN
    scale: FloatFormat = E8M0
    block: tuple[int, int] = (1, 32)


class NVFP4(BlockFormat):
    name: ClassVar[str] = "nvfp4"
    elem: FloatFormat = E2M1
    scale: FloatFormat = E4M3FN
    block: tuple[int, int] = (1, 16)
    storage: Storage = Storage.X2
    tensor_scale: FloatFormat | None = FP32


# Token-compact spellings of the standard names (two tokens each against three); the standard names stay canonical.
mx4 = MXFP4
mx8 = MXFP8
nv4 = NVFP4


class FP8FN(BlockFormat):
    """OCP e4m3 with one float32 scale per 1 x 128 block (the DeepSeek recipe). NVIDIA, gfx950 and Apple dialect."""

    name: ClassVar[str] = "fp8-fn"
    elem: FloatFormat = E4M3FN
    scale: FloatFormat = FP32
    block: tuple[int, int] = (1, 128)


class FP8FNUZ(BlockFormat):
    """The same recipe in the FNUZ dialect of gfx942 (Sirius), whose largest value is 240, not 448."""

    name: ClassVar[str] = "fp8-fnuz"
    elem: FloatFormat = E4M3FNUZ
    scale: FloatFormat = FP32
    block: tuple[int, int] = (1, 128)


_FRONTEND = {
    "QMatrix": "krn.frontend.memory",
    "QTile": "krn.frontend.memory",
    "quantize": "krn.frontend.block_scaling",
    "quantize_integers": "krn.frontend.block_scaling",
    "quantize_affine": "krn.frontend.block_scaling",
    "dequantize_affine": "krn.frontend.block_scaling",
    "scaled_product": "krn.frontend.block_scaling",
    "scaled_sum": "krn.frontend.block_scaling",
    "dequantize": "krn.frontend.block_scaling",
    "quantize_nvfp4": "krn.frontend.block_scaling",
    "dequantize_nvfp4": "krn.frontend.block_scaling",
    "mapped": "krn.frontend.block_scaling",
}


def __getattr__(name: str) -> type | Kernel:
    if name not in _FRONTEND:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_FRONTEND[name]), name)
