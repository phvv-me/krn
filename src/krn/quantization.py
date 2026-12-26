import math
from dataclasses import dataclass, field
from enum import StrEnum, auto
from functools import cached_property
from typing import ClassVar

from ._internals.dataclass import value


class Special(StrEnum):
    IEEE = auto()
    FN = auto()
    FNUZ = auto()
    FNU = auto()
    NONE = auto()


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


E5M2 = FloatFormat(5, 2)
E4M3FN = FloatFormat(4, 3, special=Special.FN)
E4M3FNUZ = FloatFormat(4, 3, special=Special.FNUZ)
E5M2FNUZ = FloatFormat(5, 2, special=Special.FNUZ)
E8M0 = FloatFormat(8, 0, signed=False, special=Special.FNU, bias=127, subnormals=False)
E2M1 = FloatFormat(2, 1, special=Special.NONE)
E2M3 = FloatFormat(2, 3, special=Special.NONE)
E3M2 = FloatFormat(3, 2, special=Special.NONE)
FP32 = FloatFormat(8, 23)


@value
class BlockFormat:
    """Codes that share a scale: `elem` is what a code means, and `scale` the format of the one scale per `block` values
    along the last axis, held in a second tensor beside the codes. `block=(1, 32)` scales 32 values along K."""

    name: ClassVar[str]
    elem: FloatFormat
    scale: FloatFormat = E8M0
    block: tuple[int, int] = (1, 32)
    tensor_scale: FloatFormat | None = None


@value
class MXFP4(BlockFormat):
    name: ClassVar[str] = "mxfp4"
    elem: FloatFormat = E2M1


@value
class MXFP6(BlockFormat):
    name: ClassVar[str] = "mxfp6"
    elem: FloatFormat = E2M3


@value
class MXFP8(BlockFormat):
    name: ClassVar[str] = "mxfp8"
    elem: FloatFormat = E4M3FN


@value
class NVFP4(BlockFormat):
    name: ClassVar[str] = "nvfp4"
    elem: FloatFormat = E2M1
    scale: FloatFormat = E4M3FN
    block: tuple[int, int] = (1, 16)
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
