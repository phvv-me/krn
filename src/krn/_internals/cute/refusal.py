"""The explained refusals of the CuTe translator. A thread-level construct points at cuda-python, which runs it; a tile
construct the translator does not print yet names the item that adds it; a launch whose tiles would run past their
tensor names the tile, the tensor and its size."""

from krn._internals.tile_dsl.refusal import TileRefusal
from krn.compiler.ir import Expr, Stmt
from krn.errors import TargetError

EXCHANGE_REASON = (
    "reading a register tile at other coordinates needs a shared-memory exchange, which CuTe translation does not print"
)
PAST_END_INSTEAD = 'launch a grid whose tiles lie inside the tensors, or run with krn.configure(backend="cuda-python")'


class Refusal(TileRefusal):
    """Builds the `TargetError` of a construct the CuTe translator refuses, named by its node type."""

    target = "CuTe DSL"
    thread_reason = "thread-level code runs only on the cuda-python backend, and CuTe DSL compiles tile-only kernels"
    open_reason = "the CuTe translator prints it in a later item (#backend-tile-cute)"

    @classmethod
    def exchange(cls, step: Expr) -> TargetError:
        return TargetError(
            "a tile value held in registers, read at other coordinates",
            cls.target,
            EXCHANGE_REASON,
            cls.thread_instead,
            span=step.span,
        )

    @classmethod
    def block_size(cls, count: int) -> TargetError:
        return TargetError(
            f"a block of {count} threads",
            cls.target,
            "CuTe DSL runs one thread per element of the block's tile, and a block holds at most 1024 threads",
            'tile the kernel into smaller blocks, or run with krn.configure(backend="cuda-python")',
        )

    @classmethod
    def threads(cls, count: int) -> TargetError:
        return TargetError(
            f"an explicit block of {count} threads",
            cls.target,
            "CuTe DSL sizes each block from its tile",
            'launch with Blocks(x, y, z) and no threads, or run with krn.configure(backend="cuda-python")',
        )

    @classmethod
    def start(cls, extent: int, step: Stmt | Expr) -> TargetError:
        return TargetError(
            f"a tile of extent {extent} that starts somewhere CuTe DSL cannot prove in range",
            cls.target,
            "a tile start must be a constant, a block index times a constant, or a loop over a tensor dimension from a "
            "constant start, so every tile can be checked against its tensor at launch",
            cls.thread_instead,
            span=step.span,
        )

    @classmethod
    def past_end(cls, tensor: tuple[str, ...], axis: int, extent: int, limit: int) -> TargetError:
        name = ".".join(tensor)
        return TargetError(
            f"a tile of extent {extent} on axis {axis} of {name}",
            cls.target,
            f"the launch would read or write past the {limit} elements of that axis, and CuTe DSL has no padded load "
            "or skipped store",
            PAST_END_INSTEAD,
        )
