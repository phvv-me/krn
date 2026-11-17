"""Well-formedness of a captured kernel, checked once before a backend emits it.

Capture checks each expression as it builds it. The rules here need the whole body: a local read on a path that never
assigned it, a value whose type disagrees with its destination, a `written` set that misses a store, the launch facts
the body needs, the storage layout of each block-shared array, and the order of asynchronous copies (`async_order`).
Which threads reach a barrier is an admission rule of the backends (`exits.check_collectives`), not a rule here. Each
rule raises a `CaptureError` at the span of the node that breaks it, so no backend sees a kernel that breaks one.
"""

from collections.abc import Iterable, Iterator

from ..errors import CaptureError, Span
from . import async_order
from .dtypes import U1
from .ir import (
    Accumulate,
    Assign,
    Atomic,
    Const,
    Dim,
    Expr,
    For,
    If,
    Intrinsic,
    Kernel,
    Load,
    Stmt,
    Store,
    TensorRef,
    TileAssign,
    TileLoad,
    TileStore,
    TileType,
    Try,
    ValueType,
    Var,
    While,
    inlined,
    tile_shape,
)
from .space import expressions, nested
from .validity import walk


def check(kernel: Kernel) -> None:
    """Raise a `CaptureError` at the first rule the kernel breaks; a well-formed kernel returns None."""
    _Check(kernel).run()


def runs_a_pass(lo: Expr, hi: Expr, step: int) -> bool:
    """Whether a `range` loop with these bounds runs at least one pass, so its body runs on every path. Only constant
    bounds prove it: a runtime bound may be empty."""
    return isinstance(lo, Const) and isinstance(hi, Const) and bool(range(int(lo.value), int(hi.value), step))


def _name(path: tuple[str, ...]) -> str:
    return ".".join(path)


def _reads(s: Stmt) -> Iterator[Expr]:
    """The expressions a statement evaluates. An assignment's target is written, not read."""
    match s:
        case Assign(value=value) | TileAssign(value=value):
            yield value
        case For(lo=lo, hi=hi):
            yield from (lo, hi)
        case _:
            yield from expressions(s)


def _shape_text(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(extent) for extent in shape) + ")"


def _type_text(t: ValueType) -> str:
    match t:
        case TileType(dtype=dtype, shape=shape):
            return f"tile<{dtype},[{','.join(str(extent) for extent in shape)}]>"
        case _:
            return str(t)


class _Check:
    """The rules of one kernel, run in the order the module doc gives them."""

    def __init__(self, kernel: Kernel) -> None:
        self.kernel = kernel

    def run(self) -> None:
        self.block(self.kernel.body, frozenset())
        self.storage()
        self.launch()
        async_order.check(self.kernel.body)

    def block(self, body: tuple[Stmt, ...], defined: frozenset[str]) -> frozenset[str]:
        """The locals that hold a value after `body` on every path, given those that hold one before it."""
        for s in body:
            defined = self.statement(s, defined)
        return defined

    def statement(self, s: Stmt, defined: frozenset[str]) -> frozenset[str]:
        for e in _reads(s):
            self.read(e, defined)
        match s:
            case Assign(var=var, value=value) | TileAssign(var=var, value=value):
                self.expect(s, var.type, value.type, f"`{var.name}`")
                return defined | {var.name}
            case Store(tensor=ref, index=index, value=value):
                self.rank(s, ref, len(index))
                self.expect(s, ref.type.dtype, value.type, f"the element stored into `{_name(ref.path)}`")
            case TileStore(tensor=ref, slices=slices, value=value):
                self.rank(s, ref, len(slices))
                tile = TileType(ref.type.dtype, tile_shape(slices))
                self.expect(s, tile, value.type, f"the tile stored into `{_name(ref.path)}`")
            case Accumulate(acc=acc, lhs=lhs, rhs=rhs):
                self.matmul(s, acc, lhs, rhs)
            case For(var=var, lo=lo, hi=hi, step=step, body=body):
                passed = self.block(body, defined | {var.name})
                if runs_a_pass(lo, hi, step):
                    return passed - {var.name}
            case While(body=body):
                self.block(body, defined)
            case If(then=then, orelse=orelse):
                return self.block(then, defined) & self.block(orelse, defined)
            case Try(body=body, handlers=handlers, orelse=orelse, final=final):
                ends = [self.block(orelse, self.block(body, defined)), *(self.block(h.body, defined) for h in handlers)]
                return frozenset.intersection(*ends) | self.block(final, defined)
        return defined

    def read(self, e: Expr, defined: frozenset[str]) -> None:
        for found in nested(inlined(e)):
            if isinstance(found, Var) and found.name not in defined:
                raise CaptureError(found.span, f"`{found.name}` is read before every path assigns it")

    def expect(self, s: Stmt, want: ValueType, got: ValueType, what: str) -> None:
        if want != got:
            raise CaptureError(s.span, f"{what} has type {_type_text(want)}, but its value has type {_type_text(got)}")

    def rank(self, s: Stmt, ref: TensorRef, indices: int) -> None:
        if indices != ref.type.rank:
            raise CaptureError(
                s.span, f"`{_name(ref.path)}` has rank {ref.type.rank} but is indexed with {indices} indices"
            )

    def matmul(self, s: Stmt, acc: Var, lhs: Expr, rhs: Expr) -> None:
        shapes = (acc.shape, lhs.shape, rhs.shape)
        if (
            any(len(shape) != 2 for shape in shapes)
            or lhs.shape[1] != rhs.shape[0]
            or (
                lhs.shape[0],
                rhs.shape[1],
            )
            != acc.shape
        ):
            raise CaptureError(
                s.span,
                f"`{acc.name} += lhs @ rhs` needs (m, k) @ (k, n) into (m, n), got {_shape_text(lhs.shape)} @ "
                f"{_shape_text(rhs.shape)} into {_shape_text(acc.shape)}",
            )

    def storage(self) -> None:
        """Block-shared arrays are declared with elements in a storage layout, and `written` names every tensor the body
        stores into.

        It may name more: an intrinsic writes through an output argument, which is no store node."""
        declared = {ref.path for ref in self.kernel.shared}
        for ref in self.kernel.shared:
            if ref.extent <= 0:
                raise CaptureError(
                    self.kernel.span,
                    f"`{_name(ref.path)}` is a block-shared array with no elements; it needs a positive extent",
                )
            self.shared_layout(ref)
        stores: set[tuple[str, ...]] = set()
        for s in walk(self.kernel.body):
            if isinstance(s, Store | TileStore):
                stores.add(s.tensor.path)
                self.declared(s.tensor, s.span, declared)
            for e in expressions(s):
                for found in nested(e):
                    if isinstance(found, Atomic):
                        stores.add(found.tensor.path)
                    if isinstance(found, Load | TileLoad | Dim | Atomic):
                        self.declared(found.tensor, found.span, declared)
        undeclared = stores - self.kernel.written
        if undeclared:
            raise CaptureError(
                self.kernel.span,
                f"the body stores into {_paths(undeclared)}, which `writes` does not name",
            )

    def shared_layout(self, ref: TensorRef) -> None:
        """A block-shared array is one dense row of whole-byte elements. Every lowering stores one C element per cell
        and addresses it by its first cell alone, so a second axis, or an element narrower than a byte, would be read
        at the wrong offset."""
        name, dtype = _name(ref.path), ref.type.dtype
        if ref.type.rank != 1:
            raise CaptureError(
                self.kernel.span,
                f"`{name}` is a block-shared array of rank {ref.type.rank}, but shared storage is one dense row "
                "addressed by one cell: declare it with one axis",
            )
        if dtype != U1 and (dtype.lane is not None or not dtype.standard):
            raise CaptureError(
                self.kernel.span,
                f"`{name}` is a block-shared array of {dtype}, which has no shared layout: shared storage holds one "
                "element of 8, 16, 32 or 64 bits per cell, so packed, sub-byte and Python-typed elements are not "
                "admitted yet (#layout-packed-admission): use a standard element type",
            )

    def declared(self, ref: TensorRef, span: Span, declared: set[tuple[str, ...]]) -> None:
        if ref.extent and ref.path not in declared:
            raise CaptureError(span, f"`{_name(ref.path)}` is a block-shared array this kernel does not declare")

    def launch(self) -> None:
        """A grid barrier needs a cooperative launch, and only a grid barrier does."""
        grid = any(
            isinstance(found, Intrinsic) and found.name == "grid.sync"
            for s in walk(self.kernel.body)
            for e in _reads(s)
            for found in nested(e)
        )
        if grid != self.kernel.cooperative:
            raise CaptureError(
                self.kernel.span,
                "the body calls `grid.sync()`, which needs a cooperative launch"
                if grid
                else "the kernel is marked cooperative but never calls `grid.sync()`",
            )


def _paths(paths: Iterable[tuple[str, ...]]) -> str:
    names = sorted(_name(path) for path in paths)
    return ", ".join(f"`{name}`" for name in names) if names else "nothing"
