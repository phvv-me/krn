"""Prints the element loads, stores and extents of the tensors a kernel reads and writes. A launch tensor is a
`ptr addrspace(1)` parameter with the ABI's extent, stride and offset fields beside it, so an element is at its offset
plus each cell times its stride. A block-shared array is a dense module global in address space 3, so its one cell is
its element offset. Bool elements and tensors nested in a struct wait for their items."""

from typing import TYPE_CHECKING

from krn.compiler.dtypes import U1, Dtype, Kind
from krn.compiler.ir import Const, Dim, Expr, Intrinsic, Load, TensorRef, qualified
from krn.errors import Span, TargetError
from krn.frontend.memory import Space

from .function import Function
from .literal import Literal
from .llvm_type import TARGET, ScalarType
from .names import llvm_name
from .pointer import Pointer, bare

if TYPE_CHECKING:
    from .failure import Failure
    from .scalars import Scalars
    from .shared_arrays import SharedArrays

GLOBAL_SPACE = 1
SHARED_SPACE = 3
CLUSTER_SPACE = 7  # the shared memory of every block of a cluster, addressed through the cluster window
SPACES = {Space.GLOBAL: GLOBAL_SPACE, Space.SHARED: SHARED_SPACE}
INDEX = "i64"
MAPA = "llvm.nvvm.mapa.shared.cluster"  # the cluster-window address of a block-shared address and a block rank
DIM_OPEN = "the NVVM printer reads the extents of launch tensors only (#nvvm-memory)"
READ_ONLY = "nc"  # the cache operator of a load through the read-only cache, `ld.global.nc`
_NO_OPERATOR = "has no LLVM 22 spelling: a nontemporal access prints a plain ld or st, which keeps the default operator"
_OTHER_INSTRUCTION = "has no LLVM 22 spelling: a volatile access prints ld.volatile or st.volatile, another instruction"
_NO_PREFETCH = (
    "has no PTX form LLVM 22 selects: llvm.prefetch prints nothing, and llvm.nvvm.prefetch aborts the compile"
)
CACHE_REFUSED = {  # the hints with no spelling in LLVM 22's NVPTX, each with the reason
    "cache.ldcg": f"the .cg load {_NO_OPERATOR}",
    "cache.ldcs": f"the .cs load {_NO_OPERATOR}",
    "cache.ldlu": f"the .lu load {_OTHER_INSTRUCTION}",
    "cache.ldcv": f"the .cv load {_OTHER_INSTRUCTION}",
    "cache.stcg": f"the .cg store {_NO_OPERATOR}",
    "cache.stcs": f"the .cs store {_NO_OPERATOR}",
    "cache.stwt": f"the .wt store {_OTHER_INSTRUCTION}",
    "cache.prefetch_l1": f"the prefetch {_NO_PREFETCH}",
    "cache.prefetch_l2": f"the prefetch {_NO_PREFETCH}",
}
CACHE_INSTEAD = "use cache.ldg or a plain load or store: a cache hint never changes a value"


def _alignment(dtype: Dtype) -> int:
    """The bytes an element's address is a multiple of: its size, and for a complex value the size of one part, as
    numpy aligns it."""
    return dtype.part.storage_bytes if dtype.part is not None else dtype.storage_bytes


def _fills_a_byte(dtype: Dtype) -> bool:
    """Whether an element is an integer below 8 bits that takes a whole byte, which holds its value.

    That is every such width but the packed ones (2 and 4 bits) and the flag u1, whose byte is 0 or 1."""
    return dtype.is_int and dtype.bits < 8 and not dtype.sub_byte and dtype != U1


class Memory:
    """Prints element accesses into one function. Index expressions are printed by `scalars`, so an index that computes
    is printed the same way as any other scalar."""

    def __init__(self, function: Function, scalars: Scalars, failure: Failure | None, shared: SharedArrays) -> None:
        self.function = function
        self.scalars = scalars
        self.failure = failure
        self.shared = shared

    @staticmethod
    def symbol(ref: TensorRef) -> str:
        """The module global of a block-shared array, prefixed so that no kernel name can take it."""
        return f"@{llvm_name(f'shared.{ref.path[-1]}')}"

    @staticmethod
    def element(ref: TensorRef, span: Span | None) -> Dtype:
        """The element type of a tensor."""
        return ref.type.dtype

    def load(self, expr: Load, operator: str = "") -> str:
        """An element of a tensor. A lane that has failed reads nothing and takes the dtype's zero (Rule 5 of
        #error-barriers), so an address computed from an unspecified value is never touched. The caller of `read` in a
        tile load guards its own read, so `read` itself stays unguarded. `operator` is the cache operator of the read,
        empty for a plain load."""
        indices = tuple(self.index(e) for e in expr.index)
        if self.failure is None:
            return self.read(expr.tensor, indices, expr.span, operator)
        dtype = expr.dtype.widened
        return self.failure.value_unless_failed(
            ScalarType.of(dtype, expr.span),
            Literal.of(0, dtype, expr.span),
            lambda: self.read(expr.tensor, indices, expr.span, operator),
        )

    def read(self, ref: TensorRef, cells: tuple[str, ...], span: Span | None, operator: str = "") -> str:
        """The element at `cells`, each an `i64` operand, loaded from its tensor. A bool is the byte of its storage that
        is not zero. A sub-byte integer is read by its lane and widened to its byte type."""
        dtype = self.element(ref, span)
        if dtype.sub_byte:
            return self._read_sub_byte(ref, cells, dtype, span)
        pointer = self.address(ref, cells, span)
        if operator == READ_ONLY:
            return self._read_only(ref, pointer, span)
        if dtype == U1:
            byte = self.function.compute(f"load i8, {pointer}, align 1")
            return self.function.compute(f"icmp ne i8 {byte}, 0")
        if _fills_a_byte(dtype):  # the low bits of the byte are the value, whatever the host left above them
            byte = self.function.compute(f"load i8, {pointer}, align 1")
            return self.function.compute(f"trunc i8 {byte} to {ScalarType.of(dtype, span)}")
        return self.function.compute(f"load {ScalarType.of(dtype, span)}, {pointer}, align {_alignment(dtype)}")

    def _read_sub_byte(self, ref: TensorRef, cells: tuple[str, ...], dtype: Dtype, span: Span | None) -> str:
        """A packed element: element e is lane e % lanes of byte e // lanes, low lanes first (the layout of
        `PackedDescriptor`). The lane shifts down and widens to its byte type, sign-extended only for a signed integer:
        a packed float's lane is its code."""
        if ref.space is not Space.GLOBAL:
            raise TargetError(
                f"a load of {dtype} elements",
                TARGET,
                "sub-byte elements are packed in global memory only, and this array is in shared memory",
                "keep the packed tensor in global memory and load its elements from there",
                span=span,
            )
        lanes = 8 // dtype.bits
        linear = self._linear(ref, cells)
        byte_index = self.function.compute(f"lshr {INDEX} {linear}, {lanes.bit_length() - 1}")
        lane = self.function.compute(f"and {INDEX} {linear}, {lanes - 1}")
        bit = self.function.compute(f"mul {INDEX} {lane}, {dtype.bits}")
        shift = self.function.compute(f"trunc {INDEX} {bit} to i8")
        base = f"%{llvm_name(qualified(ref.path))}"
        pointer = self.function.dialect.element_pointer(self.function, GLOBAL_SPACE, "i8", 1, base, byte_index)
        byte = self.function.compute(f"load i8, {pointer}, align 1")
        field = self.function.compute(f"lshr i8 {byte}, {shift}")
        if dtype.kind is not Kind.SINT:
            return self.function.compute(f"and i8 {field}, {(1 << dtype.bits) - 1}")
        drop = 8 - dtype.bits
        high = self.function.compute(f"shl i8 {field}, {drop}")
        return self.function.compute(f"ashr i8 {high}, {drop}")

    def _read_only(self, ref: TensorRef, pointer: str, span: Span | None) -> str:
        """An element through the read-only cache, `ld.global.nc`. LLVM 22 selects that instruction from its `ldg`
        intrinsic of the element's kind and width, which takes the element's alignment."""
        dtype = self.element(ref, span)
        if ref.space is not Space.GLOBAL:
            raise TargetError(
                "cache.ldg",
                TARGET,
                "the read-only cache holds global memory only, and this element is in shared memory",
                "read the shared element with a plain load",
                span=span,
            )
        kind = "f" if dtype.kind is Kind.FLOAT else "i"
        address_type, _, address = pointer.rpartition(" ")  # `invoke` types each operand, so the address goes bare
        return self.function.invoke(
            f"llvm.nvvm.ldg.global.{kind}.{kind}{dtype.bits}.p1",
            ScalarType.of(dtype, span),
            ((address_type, address), ("i32", str(dtype.storage_bytes))),
        )

    def cached(self, expr: Intrinsic) -> str:
        """A cache-hint row, through the access it names. `cache.ldg` reads through the read-only cache, and
        `cache.ldca` and `cache.stwb` are the default operators, which a plain access prints. The other hints have no
        spelling in LLVM 22's NVPTX and are refused by name, except a prefetch on a target whose dialect makes it a
        no-op: a prefetch is a hint, so Metal and the host print nothing for it. A store in a failed lane is skipped,
        like a plain store."""
        if expr.name.startswith("cache.prefetch") and self.function.dialect.prefetch_is_noop:
            return Literal.of(0, expr.dtype, expr.span)
        if expr.name in CACHE_REFUSED:
            raise TargetError(expr.name, TARGET, CACHE_REFUSED[expr.name], CACHE_INSTEAD, span=expr.span)
        target, *values = expr.args
        assert isinstance(target, Load)
        if expr.name != "cache.stwb":
            return self.load(target, READ_ONLY if expr.name == "cache.ldg" else "")
        cells = tuple(self.index(e) for e in target.index)
        value = self.scalars.value(values[0])

        def store() -> None:
            self.write(target.tensor, cells, value, expr.span)

        if self.failure is None:
            store()
        else:
            self.failure.skip_if_failed(store)
        return Literal.of(0, expr.dtype, expr.span)

    def write(self, ref: TensorRef, cells: tuple[str, ...], value: str, span: Span | None) -> None:
        """Stores `value` at the element `cells` of its tensor. A bool is stored as the byte 0 or 1."""
        dtype = self.element(ref, span)
        if dtype.sub_byte:
            raise TargetError(
                f"a store into {dtype} elements",
                TARGET,
                "sub-byte elements share their bytes, so a store is a read-modify-write that another thread may race",
                "store the values into an i8 or wider tensor, which holds one element a byte",
                span=span,
            )
        pointer = self.address(ref, cells, span)
        if dtype == U1:
            byte = self.function.compute(f"zext i1 {value} to i8")
            self.function.emit(f"store i8 {byte}, {pointer}, align 1")
            return
        if _fills_a_byte(dtype):  # the byte holds the value as an int8 or a uint8 does, so a host reads it as one
            opcode = "sext" if dtype.kind is Kind.SINT else "zext"
            byte = self.function.compute(f"{opcode} {ScalarType.of(dtype, span)} {value} to i8")
            self.function.emit(f"store i8 {byte}, {pointer}, align 1")
            return
        self.function.emit(f"store {ScalarType.of(dtype, span)} {value}, {pointer}, align {_alignment(dtype)}")

    def dim(self, expr: Dim) -> str:
        """The extent of a launch tensor along an axis: the `i64` field the ABI carries beside the pointer."""
        if expr.tensor.space is Space.SHARED:
            raise TargetError(
                f"the extent of {expr.tensor.path[-1]}",
                TARGET,
                DIM_OPEN,
                "read the extent from the launch tensor the shared array was made from, or pass it as an argument",
                span=expr.span,
            )
        return f"%{llvm_name(qualified(expr.tensor.dim(expr.axis)))}"

    def address(self, ref: TensorRef, cells: tuple[str, ...], span: Span | None) -> str:
        """The typed pointer to the element at `cells`, in the address space of its tensor."""
        dtype = self.element(ref, span)
        if dtype.sub_byte:
            raise TargetError(
                f"the address of a {dtype} element",
                TARGET,
                "sub-byte elements share their bytes, so an element has no pointer of its own",
                "read the element by value with a load, or copy the tensor as i8 or wider",
                span=span,
            )
        if ref.space is Space.SHARED:
            base, linear = self.shared.operand(self.symbol(ref)), cells[0]
        else:
            base, linear = f"%{llvm_name(qualified(ref.path))}", self._linear(ref, cells)
        whole_byte = dtype == U1 or _fills_a_byte(dtype)  # a u1 and a sub-byte integer are one byte in memory
        stored = "i8" if whole_byte else ScalarType.of(dtype, span)
        return self.function.dialect.element_pointer(
            self.function, SPACES[ref.space], stored, dtype.storage_bytes, base, linear
        )

    def pointer(self, element: Load) -> str:
        """The typed pointer to the tensor element `element`, the operand a copy takes."""
        return self.address(element.tensor, tuple(self.index(e) for e in element.index), None)

    def bare_address(self, element: Expr) -> str:
        """The bare name of the pointer to the tensor element `element`, which an intrinsic takes beside its space."""
        assert isinstance(element, Load)
        return bare(self.pointer(element))

    def distributed(self, expr: Intrinsic) -> str:
        """The element `x` of the block of cluster rank `rank`, read or written through the cluster window that `mapa`
        gives its block-shared address. A store in a failed lane is held back, like a plain store. A cluster launch runs
        these."""
        target, rank, *values = expr.args
        assert isinstance(target, Load)
        dtype = self.element(target.tensor, expr.span)
        local = (Pointer.of(SHARED_SPACE), self.bare_address(target))
        window = self.function.invoke(MAPA, Pointer.of(CLUSTER_SPACE), (local, ("i32", self.scalars.value(rank))))
        stored, align = ScalarType.of(dtype, expr.span), dtype.storage_bytes
        if expr.name == "dsmem.load":
            return self.function.compute(f"load {stored}, {Pointer.of(CLUSTER_SPACE)} {window}, align {align}")

        def store() -> None:
            value = self.scalars.value(values[0])
            self.function.emit(f"store {stored} {value}, {Pointer.of(CLUSTER_SPACE)} {window}, align {align}")

        if self.failure is None:
            store()
        else:
            self.failure.skip_if_failed(store)
        return Literal.of(0, expr.dtype, expr.span)

    def _linear(self, ref: TensorRef, cells: tuple[str, ...]) -> str:
        """The element offset of a launch tensor: off + c0 * s0 + c1 * s1 + ..., in 64-bit integers."""
        total = f"%{llvm_name(qualified(ref.offset()))}"
        for axis, cell in enumerate(cells):
            term = self.function.compute(f"mul {INDEX} {cell}, {self.stride(ref, axis)}")
            total = self.function.compute(f"add {INDEX} {total}, {term}")
        return total

    @staticmethod
    def stride(ref: TensorRef, axis: int) -> str:
        """The element stride of an axis of a launch tensor, as an i64 operand."""
        return f"%{llvm_name(qualified(ref.stride(axis)))}"

    def index(self, expr: Expr) -> str:
        """An index as an `i64`: a constant is spelled as is, a narrower integer extends by its own signedness."""
        if isinstance(expr, Const):
            return str(int(expr.value))
        if expr.dtype.is_py:
            return self.scalars.python_int(expr)
        value = self.scalars.value(expr)
        if expr.dtype.bits == 64:
            return value
        opcode = "sext" if expr.dtype.kind is Kind.SINT else "zext"
        return self.function.compute(f"{opcode} {ScalarType.of(expr.dtype, expr.span)} {value} to {INDEX}")
