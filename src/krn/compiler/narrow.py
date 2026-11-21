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
from krn.quantization import E2M1, E2M3, E3M2, E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ, E8M0, FloatFormat, Special

from ..errors import PerformanceWarning, Span, TargetError
from .dtypes import F32, Dtype, fp
from .performance import warn_once

FORMATS: Final[dict[Dtype, FloatFormat]] = {
    fp(4, 3): E4M3FN, fp(5, 2): E5M2, fp(2, 3): E2M3, fp(3, 2): E3M2, fp(2, 1): E2M1, fp(8, 0, signed=False): E8M0,
    fp(4, 3, fnuz=True): E4M3FNUZ, fp(5, 2, fnuz=True): E5M2FNUZ,
    fp(3, 4): FloatFormat(3, 4),  # f8e3m4, with an infinity and NaNs as ml_dtypes' float8_e3m4 has
    # the other floats of 3 to 7 bits, every code a number: no instruction converts one, and none has a host type
    **{
        fp(exp, man): FloatFormat(exp, man, special=Special.NONE)
        for exp, man in ((1, 1), (1, 2), (1, 3), (2, 2), (3, 1), (4, 1), (2, 4), (3, 3), (4, 2), (5, 1))
    },
}  # fmt: skip
# The FNUZ fp8 floats: composed like the OCP formats, never native, and never a product (`refuse_product`).
FNUZ_DTYPES: Final = (fp(4, 3, fnuz=True), fp(5, 2, fnuz=True))
# The narrow floats a plain `@` refuses: FNUZ, and e8m0, which is a block scale rather than an element.
PRODUCT_REFUSED: Final = (*FNUZ_DTYPES, fp(8, 0, signed=False))
NAMES: Final[dict[FloatFormat, str]] = {fmt: str(dtype) for dtype, fmt in FORMATS.items()}


# The formats some target converts in one instruction: the OCP fp8, fp6 and fp4.
INSTRUCTED: Final = (fp(4, 3), fp(5, 2), fp(2, 3), fp(3, 2), fp(2, 1))
# The 8-bit floats a narrower float computes in, in the order they are tried: each has a table of every code.
HOLDERS: Final = (fp(4, 3), fp(5, 2), fp(3, 4))


def is_narrow(dtype: Dtype) -> bool:
    return dtype.is_float and dtype.bits <= 8


def holder(dtype: Dtype) -> Dtype:
    """The float that a narrow float with no table of its own computes in.

    The owner, 2026-11-20: an 8-bit float by default, and the user names another with `via=`. It is the first
    8-bit float that holds every value of the type, so the conversion to it is exact and the result rounds once
    back: f8e4m3fn for 3 mantissa bits or fewer, f8e3m4 for f7e2m4. No 8-bit float holds f7e5m1, whose largest
    value, 98304, is past f8e5m2's, so it computes in f32."""
    values = {value for value in FORMATS[dtype].table if value == value}
    return next((wide for wide in HOLDERS if values <= set(FORMATS[wide].table)), F32)


def label(dtype: Dtype) -> str:
    """The name of a float as the frontend spells it: `f8e4m3fn`, `f4e2m1`, `f32`."""
    return str(dtype)


def native(target: Target, dtype: Dtype) -> bool:
    """Whether `target` converts this narrow float in one instruction, as its row lists in `Target.convert`.

    Only the OCP formats have one anywhere: e8m0 has none in krn's table, and the FNUZ fp8 floats and the other
    widths have none on any target."""
    return dtype in INSTRUCTED and Token.of(FORMATS[dtype]) in target.convert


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
    elif dtype in FNUZ_DTYPES:
        where = "the native target is none, since no conversion instruction takes the FNUZ convention"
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
