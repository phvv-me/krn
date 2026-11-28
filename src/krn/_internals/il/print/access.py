"""Loads and stores through a pointer value of the legal IL: the address of an element in a memory space, and the
access of a scalar or of a vector of `count` of them. A bool is the byte of its storage that is not zero, and an
integer below 8 bits that fills a byte is that byte, as `nvvm.memory` stores them. The alignment is the element's
unless the operation proves more, since an access that promises the alignment of its whole vector reads a misaligned
one wrongly."""

from ....compiler.dtypes import U1, Dtype, Kind
from ....errors import Span, TargetError
from ...nvvm.function import Function
from ...nvvm.llvm_type import ScalarType

GLOBAL_SPACE = 1
SHARED_SPACE = 3
INDEX = "i64"


def stored(dtype: Dtype, span: Span | None) -> str:
    """The LLVM type of the bytes an element of `dtype` takes in memory."""
    if dtype == U1 or _fills_a_byte(dtype):
        return "i8"
    return ScalarType.of(dtype, span)


def _fills_a_byte(dtype: Dtype) -> bool:
    return dtype.is_int and dtype.bits < 8 and not dtype.sub_byte and dtype != U1


class Access:
    """The memory accesses of one function."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def address(self, space: int, dtype: Dtype, base: str, index: str, count: int, span: Span | None) -> str:
        """The typed pointer operand of the element at `index` (an `i64` operand) of the array `base` in `space`, for an
        access of `count` consecutive elements of `dtype`."""
        f, element = self.function, stored(dtype, span)
        if dtype.sub_byte:
            raise TargetError(
                f"an access to {dtype} elements",
                f.dialect.target_name,
                "sub-byte elements share their bytes, so an element has no pointer of its own",
                "read the element by value, or copy the tensor as i8 or wider",
                span=span,
            )
        pointer = f.dialect.element_pointer(f, space, element, dtype.storage_bytes, base, index)
        if count == 1:
            return pointer
        vector = f.dialect.element_type(space, f"<{count} x {element}>")
        kind, value = pointer.rsplit(" ", 1)
        if kind == vector:
            return pointer
        return f"{vector} {f.compute(f'bitcast {kind} {value} to {vector}')}"

    def load(self, pointer: str, dtype: Dtype, count: int, align: int | None, span: Span | None) -> str:
        """The `count` elements of `dtype` at `pointer`, a vector value when `count` is above one."""
        f, element = self.function, stored(dtype, span)
        shape = element if count == 1 else f"<{count} x {element}>"
        loaded = f.compute(f"load {shape}, {pointer}, align {align or dtype.storage_bytes}")
        if dtype == U1:
            return f.compute(f"icmp ne i8 {loaded}, 0")
        if _fills_a_byte(dtype):
            return f.compute(f"trunc i8 {loaded} to {ScalarType.of(dtype, span)}")
        return loaded

    def store(self, pointer: str, value: str, dtype: Dtype, count: int, align: int | None, span: Span | None) -> None:
        """Stores `value`, one element or a vector of `count`, at `pointer`."""
        f, element = self.function, stored(dtype, span)
        if dtype == U1:
            value = f.compute(f"zext i1 {value} to i8")
        elif _fills_a_byte(dtype):
            value = f.compute(
                f"{'sext' if dtype.kind is Kind.SINT else 'zext'} {ScalarType.of(dtype, span)} {value} to i8"
            )
        shape = element if count == 1 else f"<{count} x {element}>"
        f.emit(f"store {shape} {value}, {pointer}, align {align or dtype.storage_bytes}")
