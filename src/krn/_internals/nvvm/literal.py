"""The LLVM text of a scalar constant that LLVM's parser reads back exactly."""

import struct

from krn.compiler.dtypes import I64, PY_INT, U1, Dtype, Kind
from krn.errors import Span, TargetError

from .llvm_type import TARGET, ScalarType


class Literal:
    """Booleans as `true` and `false`, integers in two's complement, and floats as the hex of their binary value: an
    f16 as `0xH` and its 16 bits, f32 and f64 as the hex of the double that holds the same value. A packed word is a
    vector of its lanes, low lane first, which a zero word spells `zeroinitializer`."""

    @classmethod
    def of(cls, value: int | float | bool, dtype: Dtype, span: Span | None = None) -> str:
        dtype = I64 if dtype == PY_INT else dtype
        ScalarType.of(dtype, span)
        if dtype == U1:
            return "true" if value else "false"
        if dtype.kind is Kind.FLOAT and dtype.bits <= 8:  # a narrow float is its code in a byte; only zero is a literal
            if value != 0:
                raise TargetError(
                    f"the literal {value} of {dtype}",
                    TARGET,
                    "a narrow float is a code, and only a conversion of a float32 makes one",
                    "write the value as a float32 and convert it with .to",
                    span=span,
                )
            return "0"
        if dtype.kind is Kind.FLOAT:
            return cls._float(float(value), dtype)
        if dtype.kind is Kind.COMPLEX and dtype.part is not None and dtype.shares_a_byte:
            return cls.of(float(value), dtype.part, span)  # two 4-bit codes in a byte: the value below a zero
        if dtype.kind is Kind.COMPLEX and dtype.part is not None:  # a real value, with a zero imaginary part
            part = ScalarType.of(dtype.part, span)
            return f"<{part} {cls.of(float(value), dtype.part, span)}, {part} {cls.of(0.0, dtype.part, span)}>"
        if dtype.kind is Kind.RATIONAL and dtype.part is not None:  # a whole number, over one
            part = ScalarType.of(dtype.part, span)
            return f"<{part} {cls.of(int(value), dtype.part, span)}, {part} 1>"
        if dtype.kind is Kind.PACKED and dtype.lane is not None:
            return cls._packed(int(value), dtype.lanes, dtype.lane, span)
        return cls._integer(int(value), dtype.bits)

    @classmethod
    def _integer(cls, value: int, bits: int) -> str:
        number = value % (1 << bits)
        return str(number - (1 << bits) if number >> (bits - 1) else number)

    @classmethod
    def _packed(cls, word: int, count: int, lane: Dtype, span: Span | None) -> str:
        """The vector of a packed word's `count` lanes of type `lane`, each read from its bits."""
        width = lane.bits
        if word % (1 << (width * count)) == 0:
            return "zeroinitializer"
        values = [(word >> (width * index)) % (1 << width) for index in range(count)]
        typed = [f"{ScalarType.of(lane, span)} {cls.of(value, lane, span)}" for value in values]
        return f"<{', '.join(typed)}>"

    @classmethod
    def _float(cls, value: float, dtype: Dtype) -> str:
        if dtype.bits == 16 and dtype.man == 7:
            return f"0xR{cls._bfloat_bits(value):04X}"
        if dtype.bits == 16:
            return f"0xH{struct.unpack('>H', struct.pack('>e', value))[0]:04X}"
        if dtype.bits == 128:
            return f"0xL{0:016X}{cls._quad_high(value):016X}"
        if dtype.bits == 32:
            value = struct.unpack(">f", struct.pack(">f", value))[0]
        return f"0x{struct.unpack('>Q', struct.pack('>d', value))[0]:016X}"

    @staticmethod
    def _quad_high(value: float) -> int:
        """The high 64 bits of the binary128 that holds the double `value` exactly; its low 64 bits are zero, since a
        double has 52 bits after its leading one and the high word of a binary128 has 48, with 4 more in the next."""
        bits = struct.unpack(">Q", struct.pack(">d", value))[0]
        sign, exponent, fraction = bits >> 63, (bits >> 52) & 0x7FF, bits & ((1 << 52) - 1)
        if exponent == 0x7FF:  # an infinity or a NaN, its payload kept at the top
            return sign << 63 | 0x7FFF << 48 | fraction >> 4
        if exponent == 0 and fraction == 0:
            return sign << 63
        if exponent == 0:  # a subnormal double is a normal binary128: its leading one becomes the hidden bit
            shift = 53 - fraction.bit_length()
            exponent, fraction = 1 - shift, (fraction << shift) & ((1 << 52) - 1)
        return sign << 63 | (exponent - 1023 + 16383) << 48 | fraction >> 4

    @staticmethod
    def _bfloat_bits(value: float) -> int:
        """The 16 bits of the bfloat nearest to `value`, ties to even, as the float32 that holds it rounds to them."""
        bits = struct.unpack(">I", struct.pack(">f", value))[0]
        if (bits & 0x7FFFFFFF) > 0x7F800000:  # a NaN keeps its sign and sets the quiet bit
            return (bits >> 16) | 0x0040
        return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
