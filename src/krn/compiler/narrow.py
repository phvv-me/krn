"""Narrow floats (fp8, fp6, fp4 and e8m0) converted in software where the target has no conversion instruction.

A narrow float is one code per byte, with the format's sign in the top bit of the code. A conversion decodes a code to
float32 with integer bit operations and encodes a float32 with round to nearest even and the PTX `.satfinite` rule:
an overflow or an infinity becomes the largest finite value, a NaN becomes the canonical NaN (the largest positive NaN
code), and a format without NaN maps a NaN to its largest positive value. The composed text lives in
`krn._internals.nvvm.narrow_floats`. Every composed conversion warns, naming its format, its target and the native
target.
"""

from typing import Final, NoReturn

from krn.facts.targets import Dtype as Token
from krn.facts.targets import Target
from krn.quantization import E2M1, E2M3, E3M2, E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ, E8M0, FloatFormat

from ..errors import PerformanceWarning, Span, TargetError
from .dtypes import Dtype, fp
from .performance import warn_once

FORMATS: Final[dict[Dtype, FloatFormat]] = {
    fp(4, 3): E4M3FN, fp(5, 2): E5M2, fp(2, 3): E2M3, fp(3, 2): E3M2, fp(2, 1): E2M1, fp(8, 0, signed=False): E8M0,
    fp(4, 3, fnuz=True): E4M3FNUZ, fp(5, 2, fnuz=True): E5M2FNUZ,
}  # fmt: skip
# The FNUZ fp8 floats: composed like the OCP formats, never native, and never a product (`refuse_product`).
FNUZ_DTYPES: Final = (fp(4, 3, fnuz=True), fp(5, 2, fnuz=True))
# The narrow floats a plain `@` refuses: FNUZ, and e8m0, which is a block scale rather than an element.
PRODUCT_REFUSED: Final = (*FNUZ_DTYPES, fp(8, 0, signed=False))
NAMES: Final[dict[FloatFormat, str]] = {fmt: str(dtype) for dtype, fmt in FORMATS.items()}


def is_narrow(dtype: Dtype) -> bool:
    return dtype.is_float and dtype.bits <= 8


def label(dtype: Dtype) -> str:
    """The name of a float as the frontend spells it: `f8e4m3fn`, `f4e2m1`, `f32`."""
    return str(dtype)


def native(target: Target, dtype: Dtype) -> bool:
    """Whether `target` converts this narrow float in one instruction, as its row lists in `Target.convert`. e8m0 has
    none in krn's table, and the FNUZ fp8 floats have none on any target."""
    fmt = FORMATS.get(dtype)
    if fmt is None or fmt is E8M0 or dtype in FNUZ_DTYPES:
        return False
    return Token.of(fmt) in target.convert


def format_of(dtype: Dtype, target: Target, span: Span | None) -> FloatFormat:
    """The format of a narrow float that the software conversion composes, or a refusal naming the formats it does."""
    if (fmt := FORMATS.get(dtype)) is None:
        raise TargetError(
            f"the software conversion of {dtype}",
            target.arch,
            f"{dtype} is a narrow float with no software composition",
            f"convert through f32 to one of {', '.join(NAMES.values())}",
            span=span,
        )
    return fmt


def warn_composed(dtype: Dtype, target: Target, span: Span | None) -> None:
    """The PerformanceWarning of a conversion composed in software: it names the format, the target and the native
    target. A conversion the target has as an instruction never composes, so it never warns."""
    if span is None:
        return
    if dtype.bits == 8 and dtype.man == 0:
        where = "the native target is none, since krn's table lists no e8m0 conversion instruction"
    elif dtype.bits == 8:
        where = "the native target is NVIDIA sm_89 or later (cvt.rn.satfinite)"
    else:
        where = "the native target is NVIDIA sm_100a, sm_101a or sm_120a (cvt.rn.satfinite)"
    warn_once(
        str(dtype),
        target.arch,
        "software-conversion",
        f"converts in software on {target.arch}; {where}",
        PerformanceWarning,
        span,
    )


def refuse_product(dtype: Dtype, target: Target, span: Span) -> NoReturn:
    """Refuse a plain `@` on a narrow float a product does not take: the FNUZ fp8 convention, which krn does not model
    in a product, and e8m0, which is a block scale. The OCP fp8, fp6 and fp4 formats fold exactly into float32."""
    if dtype in FNUZ_DTYPES:
        reason = "krn does not model the FNUZ convention in a matrix product yet"
    else:
        reason = "e8m0 is a block scale, not an element of a product"
    instead = "convert the operands to f16 with .to and multiply"
    raise TargetError(f"`@` on {dtype}", target.arch, reason, instead, span=span)
