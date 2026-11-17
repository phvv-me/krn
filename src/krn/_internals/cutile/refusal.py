"""The explained refusals of the cuTile translator: a thread-level construct points at cuda-python, which runs it, and a
tile construct the translator does not print yet names the item that adds it."""

from krn._internals.tile_dsl.refusal import TileRefusal
from krn.compiler.ir import Expr, Stmt
from krn.errors import TargetError


class Refusal(TileRefusal):
    """Builds the `TargetError` of a construct the cuTile translator refuses, named by its node type."""

    target = "cuTile"
    thread_reason = "thread-level code runs only on the cuda-python backend, and cuTile compiles tile-only kernels"
    open_reason = "the cuTile translator prints it in a later item (#backend-tile-cutile)"

    @classmethod
    def threads(cls, count: int) -> TargetError:
        return TargetError(
            f"an explicit block of {count} threads",
            cls.target,
            "cuTile sizes the threads of a tile block itself",
            'launch with Blocks(x, y, z) and no threads, or run with krn.configure(backend="cuda-python")',
        )

    @classmethod
    def unaligned(cls, extent: int, step: Stmt | Expr) -> TargetError:
        return TargetError(
            f"a tile of extent {extent} that starts at an element offset",
            cls.target,
            f"cuTile loads and stores whole tiles at tile-space indices, and this start is not provably a multiple of "
            f"{extent}",
            f"start each tile at a multiple of its extent, or {cls.thread_instead}",
            span=step.span,
        )
