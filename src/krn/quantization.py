import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum, auto
from functools import cached_property
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar

from ._internals.dataclass import Record

if TYPE_CHECKING:
    from .frontend.block_scaling import dequantize as dequantize
    from .frontend.block_scaling import dequantize_nvfp4 as dequantize_nvfp4
    from .frontend.block_scaling import quantize as quantize
    from .frontend.block_scaling import quantize_nvfp4 as quantize_nvfp4
    from .frontend.kernel import Kernel


class Special(StrEnum):
    IEEE = auto()
    FN = auto()
    FNUZ = auto()
    FNU = auto()
    NONE = auto()


class Storage(StrEnum):
    BYTE = auto()
    X2 = auto()
    PACKED = auto()


class ScalePlacement(StrEnum):
    NONE = auto()
    SWIZZLED = auto()
    PARTIAL_SUMS = auto()


@dataclass(frozen=True)
class FloatFormat:
    exp_bits: int
    man_bits: int
    signed: bool = True
    special: Special = Special.IEEE
    bias: int | None = None
    subnormals: bool = True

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
E4M3FNUZ = FloatFormat(4, 3, special=Special.FNUZ)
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
    tensor beside the codes. `block=(1, 32)` scales 32 values along K."""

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


class MXFP6(BlockFormat):
    """OCP E2M3 FP6 with one E8M0 scale per 32 values."""

    name: ClassVar[str] = "mxfp6"
    elem: FloatFormat = E2M3
    scale: FloatFormat = E8M0
    block: tuple[int, int] = (1, 32)
    storage: Storage = Storage.PACKED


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


@dataclass(frozen=True, slots=True)
class Residuals:
    """Keep plane pairs i + j <= degree. The optional plane count includes the head."""

    format: type[MXFP4 | MXFP8 | NVFP4]
    degree: int
    planes: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.format not in (MXFP4, MXFP8, NVFP4):
            raise ValueError("residuals require MXFP4, MXFP8 or NVFP4")
        if type(self.degree) is not int or self.degree < 1:
            raise ValueError("residual degree must be a positive integer")

        if self.planes is not None and (
            type(self.planes) is not int or not self.planes - 1 <= self.degree <= 2 * (self.planes - 1)
        ):
            raise ValueError("each plane and degree must contribute at least one product")

    @property
    def plane_count(self) -> int:
        return self.planes if self.planes is not None else self.degree + 1

    @property
    def products(self) -> int:
        omitted = self.degree + 1 - self.plane_count
        return (self.degree + 1) * (self.degree + 2) // 2 - omitted * (omitted + 1)


mx4 = MXFP4
mx6 = MXFP6
mx8 = MXFP8
nv4 = NVFP4


_FRONTEND = {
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
