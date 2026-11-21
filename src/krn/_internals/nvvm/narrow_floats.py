"""Narrow floats converted with NVIDIA's conversion instructions where the target has them, and with integer
instructions elsewhere.

A narrow float is its code in one byte. On NVIDIA the PTX `cvt` of the format's x2 type does the conversion
(`encode_native` and `decode_native`, chosen where `narrow.native` says the target has the instruction). Everywhere
else a conversion reads the code's fields into the bits of a float32 (`decode`) or rounds a float32's bits into the
code's fields (`encode`). The constants come from the format's own table: the largest finite code, and the largest NaN
code of a format that has one. `encode` rounds to nearest even and saturates, a NaN becomes the largest positive NaN
code (the largest value of a format with no NaN), and an e8m0 scale rounds half up at 1.5 of its linear mantissa, as
ml_dtypes does (half to even would differ at each tie).
"""

import math
import struct
from typing import Final

from krn.errors import Span
from krn.quantization import E2M1, E2M3, E3M2, E4M3FN, E5M2, FloatFormat, Special

from .function import Function

ABSOLUTE = 0x7FFFFFFF
INFINITY = 0x7F800000
FLOAT_NAN = 0x7FC00000
FLOAT_SUBNORMAL_FLOOR = 0x00400000  # the float32 bits of 2^-127, the e8m0 code 0
E8M0_HALF = 0x400000  # the float32 mantissa bit that rounds an e8m0 scale up
E8M0_CODE_NAN = 0xFF
E8M0_CODE_LARGEST = 254
# The PTX `cvt` forms of each format, as the inline asm of the LLVM IR that NVVM compiles. The PTX ISA's cvt section
# gives them, and CUTLASS (include/cutlass/float8.h, numeric_conversion.h) writes them this way. Encoding takes a pair:
# `$1` lands in the high half and `$2` in the low half, so a zero high half and the value in the low half give the code
# in the low byte. Decoding converts the low byte of `$1` into the low half of the f16x2 result, and every value of
# these formats is exact in f16. The e2m1 pair is one byte, so its cvt goes through a `.b8` register. NVVM IR 13.5 lists
# no narrow-float intrinsic, which is why the conversions are inline asm rather than `llvm.nvvm.*` calls.
PTX_ENCODE: Final[dict[FloatFormat, str]] = {
    E4M3FN: "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $2;",
    E5M2: "cvt.rn.satfinite.e5m2x2.f32 $0, $1, $2;",
    E2M3: "cvt.rn.satfinite.e2m3x2.f32 $0, $1, $2;",
    E3M2: "cvt.rn.satfinite.e3m2x2.f32 $0, $1, $2;",
    E2M1: "{ .reg .b8 byte0; cvt.rn.satfinite.e2m1x2.f32 byte0, $1, $2; cvt.u16.u8 $0, byte0; }",
}
PTX_DECODE: Final[dict[FloatFormat, str]] = {
    E4M3FN: "cvt.rn.f16x2.e4m3x2 $0, $1;",
    E5M2: "cvt.rn.f16x2.e5m2x2 $0, $1;",
    E2M3: "cvt.rn.f16x2.e2m3x2 $0, $1;",
    E3M2: "cvt.rn.f16x2.e3m2x2 $0, $1;",
    E2M1: "{ .reg .b8 byte0; cvt.u8.u16 byte0, $1; cvt.rn.f16x2.e2m1x2 $0, byte0; }",
}


class NarrowFloats:
    """Prints the decode and encode of narrow floats into one function, each returning the name of its value."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def constant(self, value: float) -> str:
        """The float32 of a Python number, as the integer bits it rounds to: a float literal is no bitcast operand."""
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        return self.function.compute(f"bitcast i32 {bits} to float")

    def encode_native(self, fmt: FloatFormat, value: str) -> str:
        """The narrow code, an i8 name, of a float32 value by NVIDIA's cvt (`PTX_ENCODE`). The zero high half encodes to
        code 0, so the code is the low byte of the pair."""
        packed = self.function.compute(f'call i16 asm "{PTX_ENCODE[fmt]}", "=h,f,f"(float 0.0, float {value})')
        return self.function.compute(f"trunc i16 {packed} to i8")

    def decode_native(self, fmt: FloatFormat, code: str) -> str:
        """The float32 of a narrow code, an i8 name, by NVIDIA's cvt to f16x2 (`PTX_DECODE`): the code is the low byte,
        and the value is the low half of the result."""
        f = self.function
        word = f.compute(f"zext i8 {code} to i16")
        pair = f.compute(f'call i32 asm "{PTX_DECODE[fmt]}", "=r,h"(i16 {word})')
        low = f.compute(f"trunc i32 {pair} to i16")
        half = f.compute(f"bitcast i16 {low} to half")
        return f.compute(f"fpext half {half} to float")

    def decode(self, fmt: FloatFormat, code: str, span: Span | None) -> str:
        """The float32 of a narrow code, an i8 name: the code's fields are read as integers into float32 bits."""
        f = self.function
        word = f.compute(f"zext i8 {code} to i32")
        top = (1 << fmt.exp_bits) - 1
        man_top = (1 << fmt.man_bits) - 1
        shifted = f.compute(f"lshr i32 {word}, {fmt.man_bits}")
        expf = f.compute(f"and i32 {shifted}, {top}")
        man = f.compute(f"and i32 {word}, {man_top}")
        expf_zero = f.compute(f"icmp eq i32 {expf}, 0")
        biased = f.compute(f"add i32 {expf}, {127 - fmt.exp_bias}")
        biased_bits = f.compute(f"shl i32 {biased}, 23")
        man_bits = f.compute(f"shl i32 {man}, {23 - fmt.man_bits}")
        normal = f.compute(f"or i32 {biased_bits}, {man_bits}")
        if fmt.subnormals:
            finite = self._decode_subnormal(fmt, man, expf_zero, normal)
        else:  # e8m0: exponent field 0 is 2^-127, which float32 holds only as a subnormal
            finite = f.compute(f"select i1 {expf_zero}, i32 {FLOAT_SUBNORMAL_FLOOR}, i32 {normal}")
        bits = self._decode_specials(fmt, expf, man, top, man_top, finite)
        if fmt.signed:
            sign_field = f.compute(f"lshr i32 {word}, {fmt.exp_bits + fmt.man_bits}")
            sign_bit = f.compute(f"and i32 {sign_field}, 1")
            sign = f.compute(f"shl i32 {sign_bit}, 31")
            bits = f.compute(f"or i32 {bits}, {sign}")
        if fmt.special is Special.FNUZ:  # the code of the sign bit alone is the one NaN, where another format has -0
            lone = f.compute(f"icmp eq i32 {word}, {1 << (fmt.exp_bits + fmt.man_bits)}")
            bits = f.compute(f"select i1 {lone}, i32 {FLOAT_NAN}, i32 {bits}")
        return f.compute(f"bitcast i32 {bits} to float")

    def encode(self, fmt: FloatFormat, value: str, span: Span | None) -> str:
        """The narrow code, an i8 name, of a float32 value: rounded to nearest even, saturated, and NaN for a NaN."""
        if fmt.special is Special.FNU:
            return self._encode_e8m0(value)
        f = self.function
        table = fmt.table
        magnitudes = range(1 << (fmt.bits - int(fmt.signed)))
        largest = max(code for code in magnitudes if math.isfinite(table[code]))
        nans = [code for code in magnitudes if math.isnan(table[code])]
        nan_code = max(nans) if nans else largest  # an FNUZ format: its NaN is the sign bit, put in below
        emin = 1 - fmt.exp_bias
        bits = f.compute(f"bitcast float {value} to i32")
        absolute = f.compute(f"and i32 {bits}, {ABSOLUTE}")
        is_nan = f.compute(f"icmp ugt i32 {absolute}, {INFINITY}")
        exponent = f.compute(f"lshr i32 {absolute}, 23")
        fraction = f.compute(f"and i32 {absolute}, 8388607")
        implicit = f.compute(f"or i32 {fraction}, 8388608")
        exponent_zero = f.compute(f"icmp eq i32 {exponent}, 0")
        significand = f.compute(f"select i1 {exponent_zero}, i32 0, i32 {implicit}")  # a float32 subnormal has no 1
        unbiased = f.compute(f"sub i32 {exponent}, 127")
        above = f.compute(f"icmp sgt i32 {unbiased}, {emin}")
        kept_exponent = f.compute(f"select i1 {above}, i32 {unbiased}, i32 {emin}")
        gap = f.compute(f"sub i32 {kept_exponent}, {unbiased}")
        code = self._round_half_even(f, significand, gap, 23 - fmt.man_bits)
        steps = f.compute(f"sub i32 {kept_exponent}, {emin}")
        scaled = f.compute(f"shl i32 {steps}, {fmt.man_bits}")
        magnitude = f.compute(f"add i32 {scaled}, {code}")
        over = f.compute(f"icmp ugt i32 {magnitude}, {largest}")
        magnitude = f.compute(f"select i1 {over}, i32 {largest}, i32 {magnitude}")
        magnitude = f.compute(f"select i1 {is_nan}, i32 {nan_code}, i32 {magnitude}")
        if fmt.signed:
            magnitude = self._signed_code(fmt, bits, is_nan, magnitude)
        return f.compute(f"trunc i32 {magnitude} to i8")

    def _signed_code(self, fmt: FloatFormat, bits: str, is_nan: str, magnitude: str) -> str:
        """The code of a magnitude with the sign of the float32 `bits`, a NaN with none.

        An FNUZ format has no negative zero and one NaN, the code of the sign bit alone: a zero magnitude takes
        no sign, and a NaN, whose magnitude was set to the largest, is replaced by that code."""
        f, top = self.function, 1 << (fmt.exp_bits + fmt.man_bits)
        sign_bit = f.compute(f"lshr i32 {bits}, 31")
        sign = f.compute(f"shl i32 {sign_bit}, {fmt.exp_bits + fmt.man_bits}")
        sign = f.compute(f"select i1 {is_nan}, i32 0, i32 {sign}")
        if fmt.special is not Special.FNUZ:
            return f.compute(f"or i32 {magnitude}, {sign}")
        is_zero = f.compute(f"icmp eq i32 {magnitude}, 0")
        sign = f.compute(f"select i1 {is_zero}, i32 0, i32 {sign}")
        signed = f.compute(f"or i32 {magnitude}, {sign}")
        return f.compute(f"select i1 {is_nan}, i32 {top}, i32 {signed}")

    def _decode_subnormal(self, fmt: FloatFormat, man: str, expf_zero: str, normal: str) -> str:
        """A subnormal code is man * 2^(1 - bias - M). Its leading bit gives the float32 exponent and the bits below it
        the fraction, and a zero code is +0."""
        f = self.function
        leading = f.invoke("llvm.ctlz.i32", "i32", (("i32", man), ("i1", "false")))
        position = f.compute(f"sub i32 31, {leading}")
        biased = f.compute(f"add i32 {position}, {128 - fmt.exp_bias - fmt.man_bits}")
        biased_bits = f.compute(f"shl i32 {biased}, 23")
        shift = f.compute(f"sub i32 23, {position}")
        fraction = f.compute(f"shl i32 {man}, {shift}")
        fraction_bits = f.compute(f"and i32 {fraction}, 8388607")
        subnormal = f.compute(f"or i32 {biased_bits}, {fraction_bits}")
        nonzero = f.compute(f"icmp ne i32 {man}, 0")
        subnormal = f.compute(f"select i1 {nonzero}, i32 {subnormal}, i32 0")
        return f.compute(f"select i1 {expf_zero}, i32 {subnormal}, i32 {normal}")

    def _decode_specials(self, fmt: FloatFormat, expf: str, man: str, top: int, man_top: int, finite: str) -> str:
        """The NaN and infinity codes of a format replace the finite value; a format with no special codes keeps it."""
        f = self.function
        if fmt.special in (Special.NONE, Special.FNUZ):  # the one NaN of an FNUZ format is set by `decode`
            return finite
        is_top = f.compute(f"icmp eq i32 {expf}, {top}")
        if fmt.special is Special.IEEE:
            man_zero = f.compute(f"icmp eq i32 {man}, 0")
            special = f.compute(f"select i1 {man_zero}, i32 {INFINITY}, i32 {FLOAT_NAN}")
            return f.compute(f"select i1 {is_top}, i32 {special}, i32 {finite}")
        if fmt.special is Special.FN:  # e4m3fn: only the all-ones exponent with the all-ones fraction is NaN
            man_top_code = f.compute(f"icmp eq i32 {man}, {man_top}")
            is_top = f.compute(f"and i1 {is_top}, {man_top_code}")
        return f.compute(f"select i1 {is_top}, i32 {FLOAT_NAN}, i32 {finite}")

    def _encode_e8m0(self, value: str) -> str:
        """An e8m0 scale is `(|x| + 2^22) >> 23` on the float's bits, the power of two whose exponent the top mantissa
        bit rounds, saturated to 2^127. A float32 subnormal rounds up only above 2^-127, one bit later, as ml_dtypes
        does.
        Zero, a negative value and a NaN have no e8m0 code and become 0xFF."""
        f = self.function
        bits = f.compute(f"bitcast float {value} to i32")
        absolute = f.compute(f"and i32 {bits}, {ABSOLUTE}")
        subnormal = f.compute(f"icmp ult i32 {absolute}, 8388608")
        one = f.compute(f"zext i1 {subnormal} to i32")
        bumped = f.compute(f"add i32 {absolute}, {E8M0_HALF}")
        bumped = f.compute(f"sub i32 {bumped}, {one}")
        rounded = f.compute(f"lshr i32 {bumped}, 23")
        saturated = f.compute(f"icmp ugt i32 {rounded}, {E8M0_CODE_LARGEST}")
        code = f.compute(f"select i1 {saturated}, i32 {E8M0_CODE_LARGEST}, i32 {rounded}")
        negative = f.compute(f"icmp slt i32 {bits}, 0")
        is_zero = f.compute(f"icmp eq i32 {absolute}, 0")
        is_nan = f.compute(f"icmp ugt i32 {absolute}, {INFINITY}")
        invalid = f.compute(f"or i1 {negative}, {is_zero}")
        invalid = f.compute(f"or i1 {invalid}, {is_nan}")
        code = f.compute(f"select i1 {invalid}, i32 {E8M0_CODE_NAN}, i32 {code}")
        return f.compute(f"trunc i32 {code} to i8")

    def _round_half_even(self, f: Function, significand: str, gap: str, base: int) -> str:
        """The significand shifted right by `base + gap` bits, rounded to nearest with ties to even. A count past 31
        drops every bit, and the half then lies past the significand, so the result is zero."""
        count = f.compute(f"add i32 {gap}, {base}")
        big = f.compute(f"icmp sgt i32 {count}, 31")
        shift = f.compute(f"select i1 {big}, i32 31, i32 {count}")
        kept = f.compute(f"lshr i32 {significand}, {shift}")
        one = f.compute(f"shl i32 1, {shift}")
        mask = f.compute(f"sub i32 {one}, 1")
        dropped = f.compute(f"and i32 {significand}, {mask}")
        half_shift = f.compute(f"sub i32 {shift}, 1")
        half = f.compute(f"shl i32 1, {half_shift}")
        passed = f.compute(f"icmp ugt i32 {dropped}, {half}")
        tied = f.compute(f"icmp eq i32 {dropped}, {half}")
        low = f.compute(f"and i32 {kept}, 1")
        odd = f.compute(f"icmp ne i32 {low}, 0")
        breaks = f.compute(f"and i1 {tied}, {odd}")
        up = f.compute(f"or i1 {passed}, {breaks}")
        bump = f.compute(f"zext i1 {up} to i32")
        return f.compute(f"add i32 {kept}, {bump}")
