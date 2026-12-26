from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from ..llvm.dialect import DEVICE_SPACE, THREADGROUP_SPACE
from ..llvm.function import Function
from ..llvm.operand import Operand, build, element_of, lanes
from .spellings import Attr, spells

FUNCTION = "__tensorops_impl_matmul2d_op_"
DESCRIBE = {
    DEVICE_SPACE: "air.init_strided_private_tensor.i32.global",
    THREADGROUP_SPACE: "air.init_strided_private_tensor.i32.local",
}
ELEMENTS = {
    "f32": (0, "f32", 0x10000020),
    "f16": (1, "f16", 0x10000010),
    "bf16": (2, "b16", -0x6FFFFFF0),
    "i8": (3, "i8", 0x20000008),
}
SUMS = {"float": ("f32", 0x10000020), "i32": ("i32", 0x20000020)}
TENSOR = ("%struct._tensor_t", "opaque")
DESCRIPTOR = ('%"struct.mpp::tensor_ops::matmul2d_descriptor"', "{ i32, i32, i32, i8, i8, i8, i32 }")
REDUCTIONS = {"add": ("0", "0.0"), "max": ("1", "0xFFF0000000000000")}
LANES = 32
ROW_LANES = 4


def _numbers(function: Function, *values: str) -> str:
    """An `i8*` to the numbers `values` in a local array of i32."""
    name = function.generated("numbers")
    function.array(name, "i32", len(values))
    for index, number in enumerate(values):
        function.emit(f"store i32 {number}, {function.element(name, 'i32', str(index))}")
    return function.compute(f"bitcast i32* {function.local_base(name)} to i8*")


def _struct(function: Function, named: tuple[str, str], pointer: str) -> tuple[str, str]:
    """The `i8*` `pointer` as a pointer to the struct Metal's functions take, which they are linked by."""
    kind = f"{function.struct(*named)}*"
    return kind, function.compute(f"bitcast i8* {pointer} to {kind}")


class Product:
    """One `matmul2d` of a SIMD-group, as the calls of it are spelled: `rows` by `columns` over `depth`.

    Metal supplies the functions when it builds the pipeline: each takes the operation's shape and the codes of its
    three element types."""

    def __init__(
        self,
        function: Function,
        kinds: tuple[str, str, str],
        shape: tuple[int, int, int],
        crossed: tuple[int, int] = (0, 0),
        *,
        adds: bool = True,
    ) -> None:
        left, right, total = kinds
        self.function, self.total = function, total
        self.numbers = (*shape, crossed[0] | crossed[1] << 8, int(adds))
        flags = (("i8", str(crossed[0])), ("i8", str(crossed[1])), ("i8", "0"))
        self.shape: tuple[tuple[str, str], ...] = (
            *(("i32", str(n)) for n in shape),
            *flags,
            ("i32", str(int(adds))),
        )
        self.kinds = tuple(("i32", str(code)) for code in (ELEMENTS[left][2], ELEMENTS[right][2], SUMS[total][1]))
        with function.entry():
            self.width = ("i32", function.invoke("air.get_simdgroup_size.i32", "i32", ()))

    def call(self, name: str, result: str, *operands: tuple[str, str]) -> str:
        return self.function.invoke(f"{FUNCTION}cooperative_{name}", result, operands)


class Share(ABC):
    """What each lane holds of a tile, in a stack block of `element`s whose size and layout the device decides."""

    def __init__(self, product: Product, element: str, size: str) -> None:
        function = product.function
        self.product, self.element = product, element
        self.held = ("i8*", function.compute(f"alloca i8, i64 {size}, align 4"))

    @abstractmethod
    def pointer(self, slot: int) -> str:
        """The `i8*` of element `slot`, and of the whole block for -1."""

    def slot(self, slot: int) -> str:
        """The typed pointer of element `slot`."""
        kind = f"{self.element}*"
        return f"{kind} {self.product.function.compute(f'bitcast i8* {self.pointer(slot)} to {kind}')}"

    def fill(self, values: Sequence[str]) -> None:
        for slot, value in enumerate(values):
            self.product.function.emit(f"store {self.element} {value}, {self.slot(slot)}")

    def read(self, count: int) -> str:
        """The vector of the block's `count` elements."""
        function = self.product.function
        loads = tuple(function.compute(f"load {self.element}, {self.slot(slot)}") for slot in range(count))
        return build(function, self.element, loads)


class Factor(Share):
    """The lanes' shares of a product's left factor (operand 0) or of its sum (operand 2)."""

    def __init__(self, product: Product, operand: int, element: str) -> None:
        self.operation = (("i32", str(operand)), *product.shape)
        with product.function.entry():
            size = product.call("tensor_data_size", "i64", *self.operation, *product.kinds, product.width)
            super().__init__(product, element, size)
        product.call("tensor_init", "void", *self.operation, self.held, *product.kinds, product.width)

    def pointer(self, slot: int) -> str:
        operands = (*self.operation, self.held, ("i16 zeroext", str(slot)), *self.product.kinds)
        return self.product.call("tensor_get_element_pointer", "i8*", *operands)

    def place(self, slot: int, into: str) -> None:
        """Write the column and the row of element `slot` to the two i32 at the `i8*` `into`."""
        index, counts = ("i16 zeroext", str(slot)), ("i32", str(SUMS["i32"][1]))
        operands = (*self.operation, self.held, index, ("i8*", into), counts, self.product.width, *self.product.kinds)
        self.product.call("tensor_get_coordinate", "void", *operands)


class Rows(Share):
    """One element a row of a product's sum, held by every lane that holds a part of the row."""

    def __init__(self, product: Product, element: str) -> None:
        along = ("i32", "0")
        with product.function.entry():
            size = product.call(
                "reduction_destination_data_size", "i64", *product.shape, along, *product.kinds, product.width
            )
            super().__init__(product, element, size)
        operands = (self.held, *product.shape, along, *product.kinds, product.width)
        product.call("reduction_destination_tensor_init", "void", *operands)

    def pointer(self, slot: int) -> str:
        operands = (*self.product.shape, self.held, ("i16 zeroext", str(slot)), *self.product.kinds)
        return self.product.call("reduction_destination_tensor_get_element_pointer", "i8*", *operands)


@spells("apple.tile")
def _tile(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """The private tensor that describes the tile, its columns innermost, whose elements are adjacent."""
    source, stride, rows, columns = operands
    with function.entry():
        size = function.invoke("air.get_descriptor_size_tensor", "i16", (("i16", "2"), ("i16", "4")))
        tensor = function.compute(f"alloca i8, i64 {function.compute(f'zext i16 {size} to i64')}, align 8")
    extents, strides = (_numbers(function, *pair) for pair in ((columns.text, rows.text), ("1", stride.text)))
    function.invoke(
        DESCRIBE[source.space or DEVICE_SPACE],
        "void",
        (
            _struct(function, TENSOR, tensor),
            ("i16", "2"),
            source.pair,
            ("i8*", extents),
            ("i8*", strides),
            ("i8", str(ELEMENTS[str(attrs["elem"])][0])),
            (source.type, "null"),
            ("i32", "0"),
            ("i8", "-1"),
        ),
    )
    return tensor


@spells("apple.tile_multiply_accumulate")
def _multiply(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    left, right, *held = operands
    total = element_of(held[0].type) if held else "float"
    a, b = str(attrs["a_elem"]), str(attrs["b_elem"])
    crossed = int(bool(attrs["a_crossed"])), int(bool(attrs["b_crossed"]))
    product = Product(function, (a, b, total), _shape(attrs), crossed, adds=bool(held))
    found = Factor(product, 2, total)
    if held:
        found.fill(lanes(function, held[0]))
    first, second = ("tg_" if attrs[shared] else "dv_" for shared in ("a_shared", "b_shared"))
    source = ("i8*", left.text), *_extents(attrs["a_columns"])
    if left.is_vector:
        factor = Factor(product, 0, element_of(left.type))
        factor.fill(lanes(function, left))
        first, source = "", (("i8*", factor.pointer(-1)),)
    descriptor = _struct(function, DESCRIPTOR, _numbers(function, *map(str, product.numbers)))
    function.invoke(
        f"{FUNCTION}run_cooperative_{first}{ELEMENTS[a][1]}_{second}{ELEMENTS[b][1]}_{SUMS[total][0]}_v2",
        "void",
        (
            descriptor,
            *source,
            ("i8*", right.text),
            *_extents(attrs["b_columns"]),
            ("i8*", found.pointer(-1)),
            product.width,
        ),
    )
    return found.read(product.numbers[0] * product.numbers[1] // LANES)


@spells("apple.tile_places")
def _places(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """The places of the elements of a product, found once a kernel."""
    shape, elem = _shape(attrs), str(attrs["elem"])
    return function.once(f"tile places {elem} {shape}", lambda: _found_places(function, elem, shape))


@spells("apple.tile_rows")
def _rows(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    elem = str(attrs["elem"])
    product = Product(function, (elem, elem, "float"), _shape(attrs))
    tile, found = Factor(product, 2, "float"), Rows(product, "float")
    tile.fill(lanes(function, operands[0]))
    code, identity = REDUCTIONS[str(attrs["op"])]
    ends = (("i8*", tile.pointer(-1)), ("i8*", found.pointer(-1)))
    product.call(
        "destination_reduce_rows_f32",
        "void",
        *(*product.shape, *ends, ("float", identity), ("i32", code), *product.kinds[:2]),
    )
    return found.read(product.numbers[0] * ROW_LANES // LANES)


def _extents(columns: Attr) -> tuple[tuple[str, str], ...]:
    """The rank of a tile in memory and its extents the kernel fixes, innermost first and -1 for one it does not."""
    return tuple(("i32", str(n)) for n in (2, 0, 0, 0, columns, -1))


def _shape(attrs: Mapping[str, Attr]) -> tuple[int, int, int]:
    rows, columns, depth = (int(attrs[name]) for name in ("rows", "columns", "depth"))
    return rows, columns, depth


def _found_places(function: Function, elem: str, shape: tuple[int, int, int]) -> str:
    """The vector of the column and the row of each element, as the device answers them."""
    held, into = Factor(Product(function, (elem, elem, "float"), shape), 2, "float"), _numbers(function, "0", "0")
    pair, found = function.compute(f"bitcast i8* {into} to <2 x i32>*"), []
    for slot in range(shape[0] * shape[1] // LANES):
        held.place(slot, into)
        place = function.compute(f"load <2 x i32>, <2 x i32>* {pair}, align 4")
        found += [function.compute(f"extractelement <2 x i32> {place}, i32 {axis}") for axis in range(2)]
    return build(function, "i32", tuple(found))
