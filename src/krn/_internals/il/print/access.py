from ....compiler.dtypes import U1, Dtype, Kind
from ....errors import Span, TargetError
from ...dataclass import node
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


def _lanes(element: str, count: int) -> str:
    return element if count == 1 else f"<{count} x {element}>"


@node
class Access:
    """The memory accesses of one function."""

    function: Function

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

    def load_packed(self, space: int, dtype: Dtype, base: str, index: str) -> str:
        """The element at `index` (an `i64` operand) of the packed array `base`, as its `widened` byte: element e is
        lane e % lanes of byte e // lanes, low lanes first (the layout of `PackedDescriptor`). A signed integer is
        extended from its top bit, and an unsigned one or a float code keeps its bits."""
        f, lanes = self.function, 8 // dtype.bits
        byte_index = f.compute(f"lshr {INDEX} {index}, {lanes.bit_length() - 1}")
        lane = f.compute(f"and {INDEX} {index}, {lanes - 1}")
        shift = f.compute(f"trunc {INDEX} {f.compute(f'mul {INDEX} {lane}, {dtype.bits}')} to i8")
        pointer = f.dialect.element_pointer(f, space, "i8", 1, base, byte_index)
        field = f.compute(f"lshr i8 {f.compute(f'load i8, {pointer}, align 1')}, {shift}")
        if dtype.kind is not Kind.SINT:
            return f.compute(f"and i8 {field}, {(1 << dtype.bits) - 1}")
        drop = 8 - dtype.bits
        return f.compute(f"ashr i8 {f.compute(f'shl i8 {field}, {drop}')}, {drop}")

    def load(self, pointer: str, dtype: Dtype, count: int, align: int | None, span: Span | None) -> str:
        """The `count` elements of `dtype` at `pointer`, a vector value when `count` is above one."""
        f, element = self.function, stored(dtype, span)
        shape = _lanes(element, count)
        loaded = f.compute(f"load {shape}, {pointer}, align {align or dtype.storage_bytes}")
        if dtype == U1:
            return f.compute(f"icmp ne {shape} {loaded}, {'0' if count == 1 else 'zeroinitializer'}")
        if _fills_a_byte(dtype):
            return f.compute(f"trunc {shape} {loaded} to {_lanes(ScalarType.of(dtype, span), count)}")
        return loaded

    def store(self, pointer: str, value: str, dtype: Dtype, count: int, align: int | None, span: Span | None) -> None:
        """Stores `value`, one element or a vector of `count`, at `pointer`."""
        f, element = self.function, stored(dtype, span)
        shape = _lanes(element, count)
        if dtype == U1:
            value = f.compute(f"zext {_lanes('i1', count)} {value} to {shape}")
        elif _fills_a_byte(dtype):
            extend = "sext" if dtype.kind is Kind.SINT else "zext"
            value = f.compute(f"{extend} {_lanes(ScalarType.of(dtype, span), count)} {value} to {shape}")
        f.emit(f"store {shape} {value}, {pointer}, align {align or dtype.storage_bytes}")
