from ....compiler.dtypes import U1, Dtype, Kind
from ....errors import Span, TargetError

TARGET = "cuda-python (NVVM IR)"
FLOAT_TYPES = {(16, 10): "half", (16, 7): "bfloat", (32, 23): "float", (64, 52): "double", (128, 112): "fp128"}
INTEGER_BITS = (*range(1, 9), 16, 32, 64)


class ScalarType:
    """The LLVM type of a scalar `Dtype`. Signedness is carried by the operations, not by the type."""

    @classmethod
    def of(cls, dtype: Dtype, span: Span | None = None) -> str:
        if dtype == U1:
            return "i1"
        if dtype.kind in (Kind.UINT, Kind.SINT) and dtype.bits in INTEGER_BITS:
            return f"i{dtype.bits}"
        if dtype.kind is Kind.FLOAT and (dtype.bits, dtype.man) in FLOAT_TYPES:
            return FLOAT_TYPES[dtype.bits, dtype.man]
        if dtype.kind is Kind.FLOAT and dtype.bits <= 8:
            return "i8"
        if dtype.shares_a_byte:
            return "i8"
        if dtype.part is not None:
            return f"<2 x {cls.of(dtype.part, span)}>"
        if dtype.kind is Kind.PACKED and dtype.lane is not None:
            return f"<{dtype.lanes} x {cls.of(dtype.lane, span)}>"
        if dtype.kind is Kind.PY_INT:
            return "i64"
        if dtype.kind is Kind.TOKEN:
            return "i64"
        if dtype.kind is Kind.PY_FLOAT:
            raise TargetError(
                f"the scalar {dtype.kind.value}, an unresolved Python literal",
                TARGET,
                "the IR leaves this value without a dtype, so the printer has no LLVM type to give it",
                "give the value a dtype, such as T.f32(1.0) in place of the bare literal",
                span=span,
            )
        raise TargetError(
            f"the scalar {dtype}",
            TARGET,
            "the NVVM printer has no LLVM type for it (i1 through i8, i16, i32, i64, half, float, double)",
            "use an f16, f32 or f64 scalar, or an 8, 16, 32 or 64-bit integer",
            span=span,
        )
