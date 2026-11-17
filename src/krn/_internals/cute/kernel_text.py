"""Prints one tile-only checked kernel as CuTe DSL: a `cute.kernel` in which each thread owns one element of its block's
tile. A block's threads take the shape of the tile of its first store, the second axis along x so that a warp reads
consecutive columns.

Its parameters are the launch tensors and scalars in declaration order. A struct of `Const` fields has no launch field
and is folded at capture, so it is not a parameter. A kernel with block-shared memory, per-lane errors, a grid barrier,
a captured tensor, a returned array or a struct with fields is refused before any text is printed.
"""

import math
from collections.abc import Iterator, Sequence

from krn._internals.cutile.kernel_text import takes_argument
from krn.compiler.ir import For, If, Kernel, Stmt, StructType, TileStore, tile_shape

from .expressions import CuTeExpressions, annotation
from .printed import Printed
from .refusal import Refusal
from .statements import INDENT, CuTeStatements

HEADER = "import cutlass\nimport cutlass.cute as cute\nfrom cuda.bindings.driver import CUstream\n\n\n@cute.kernel\n"
HOME = {1: ("_tx",), 2: ("_ty", "_tx")}
MAX_THREADS = 1024


class CuTeKernel:
    """Prints a kernel's function: its parameters, its block and thread indices, then its body at one indent."""

    @classmethod
    def emit(cls, kernel: Kernel) -> Printed:
        cls._refuse_open_parts(kernel)
        shape = _block_shape(kernel)
        if (home := HOME.get(len(shape))) is None:
            raise Refusal.unsupported(f"a tile of rank {len(shape)}", kernel.span)
        block = _block(shape)
        expressions = CuTeExpressions(home)
        body = CuTeStatements(expressions, shape).block(kernel.body, depth=1)
        params = tuple((name, annotation(kind)) for name, kind in kernel.params if takes_argument(kind))
        header = ", ".join(f"{name}: {kind}" for name, kind in params)
        indices = f"{INDENT}_bx, _by, _bz = cute.arch.block_idx()\n{INDENT}_tx, _ty, _tz = cute.arch.thread_idx()\n"
        text = f"{HEADER}def {kernel.name}({header}):\n{indices}" + "\n".join(body) + "\n"
        return Printed(name=kernel.name, text=text, params=params, block=block, bounds=tuple(expressions.bounds))

    @staticmethod
    def _refuse_open_parts(kernel: Kernel) -> None:
        if not kernel.tiled:
            raise Refusal.thread_feature("a kernel with no tile operation, which runs one thread per item", kernel.span)
        if kernel.shared:
            raise Refusal.thread_feature("block-shared memory", kernel.span)
        if kernel.errors is not None:
            raise Refusal.thread_feature("the per-lane error records of a kernel that can fail", kernel.span)
        if kernel.cooperative:
            raise Refusal.thread_feature("the grid barrier of a cooperative kernel", kernel.span)
        if kernel.captures:
            raise Refusal.unsupported("the tensors that callables capture", kernel.span)
        if kernel.outputs:
            raise Refusal.unsupported("the arrays a kernel returns", kernel.span)
        if any(isinstance(kind, StructType) and kind.fields for _, kind in kernel.params):
            raise Refusal.unsupported("a struct parameter with runtime fields", kernel.span)


def _block_shape(kernel: Kernel) -> tuple[int, ...]:
    """The tile shape of the first store in the kernel, which every tile of the kernel is computed on."""
    for stmt in _statements(kernel.body):
        if isinstance(stmt, TileStore):
            return tile_shape(stmt.slices)
    raise Refusal.unsupported("a tile kernel with no tile store", kernel.span)


def _statements(body: Sequence[Stmt]) -> Iterator[Stmt]:
    for stmt in body:
        yield stmt
        if isinstance(stmt, For):
            yield from _statements(stmt.body)
        elif isinstance(stmt, If):
            yield from _statements(stmt.then)
            yield from _statements(stmt.orelse)


def _block(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """The thread block of a tile: its rows along y and its columns along x, as CuTe DSL lays out thread indices."""
    block = (shape[0], 1, 1) if len(shape) == 1 else (shape[1], shape[0], 1)
    if math.prod(block) > MAX_THREADS:
        raise Refusal.block_size(math.prod(block))
    return block
