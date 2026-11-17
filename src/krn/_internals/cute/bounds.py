"""The launch-time proof that every tile a kernel reads or writes lies inside its tensor.

CuTe DSL has no padded load and no skipped store, so each tile must lie inside its tensor. The translator cannot know
the tensor sizes or the grid, so it records one `Bound` per tile slice, and the backend checks each bound against the
launch: the last start a block index or a loop reaches, plus the tile's extent, must not pass the end of the axis.
"""

from collections.abc import Mapping

from krn._internals.dataclass import value
from krn.compiler.ir import (
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    For,
    Intrinsic,
    Op,
    SliceExpr,
    Stmt,
    TensorRef,
    Truncate,
    Var,
)

from .refusal import Refusal

AXES = {"x": 0, "y": 1, "z": 2}
type Shapes = Mapping[tuple[str, ...], tuple[int, ...]]


def block_axis(name: str) -> int | None:
    """The grid axis (0, 1 or 2) of a `block.index.<axis>` intrinsic, None for any other intrinsic."""
    head, _, axis = name.rpartition(".")
    return AXES.get(axis) if head == "block.index" else None


def _unwrap(expr: Expr) -> Expr:
    """The value under the checked conversions the IR puts around an index, which keep the value."""
    while isinstance(expr, Cast) and not isinstance(expr, Truncate):
        expr = expr.operand
    return expr


@value
class Bound:
    """One tile slice's obligation. `kind` is `block` (the start is `scale` times the index on `block_axis`), `fixed`
    (the start is `scale`), or `loop` (the starts run from `scale` by `step` while below the extent of `over`)."""

    tensor: tuple[str, ...]
    axis: int
    extent: int
    kind: str
    scale: int = 0
    step: int = 1
    block_axis: int = 0
    over: tuple[str, ...] = ()
    over_axis: int = 0

    @classmethod
    def of(cls, tensor: TensorRef, axis: int, sl: SliceExpr, loops: Mapping[str, For], step: Stmt | Expr) -> Bound:
        """The obligation of the slice `sl` of `tensor` on `axis`. A start outside the three forms is refused."""
        extent = 1 if sl.squeeze else sl.extent
        path = tensor.path
        start = _unwrap(sl.start)
        match start:
            case Const(value=int() as value):
                return cls(tensor=path, axis=axis, extent=extent, kind="fixed", scale=value)
            case Intrinsic(name=name) if block_axis(name) is not None:
                return cls(
                    tensor=path, axis=axis, extent=extent, kind="block", scale=1, block_axis=block_axis(name) or 0
                )
            case Binary(op=Op.MUL, lhs=lhs, rhs=rhs):
                index, factor = _unwrap(lhs), _unwrap(rhs)
                grid_axis = block_axis(index.name) if isinstance(index, Intrinsic) else None
                if grid_axis is not None and isinstance(factor, Const) and isinstance(factor.value, int):
                    return cls(
                        tensor=path, axis=axis, extent=extent, kind="block", scale=factor.value, block_axis=grid_axis
                    )
            case Var(name=name) if name in loops:
                loop = loops[name]
                if isinstance(loop.lo, Const) and isinstance(loop.lo.value, int) and isinstance(loop.hi, Dim):
                    return cls(
                        tensor=path,
                        axis=axis,
                        extent=extent,
                        kind="loop",
                        scale=loop.lo.value,
                        step=loop.step,
                        over=loop.hi.tensor.path,
                        over_axis=loop.hi.axis,
                    )
        raise Refusal.start(extent, step)

    def check(self, shapes: Shapes, grid: tuple[int, int, int]) -> None:
        """Refuse the launch when the last tile of this slice would pass the end of its axis."""
        last = self._last_start(shapes, grid)
        limit = shapes[self.tensor][self.axis]
        if last is not None and last + self.extent > limit:
            raise Refusal.past_end(self.tensor, self.axis, self.extent, limit)

    def _last_start(self, shapes: Shapes, grid: tuple[int, int, int]) -> int | None:
        """The start of the last tile this slice reaches in the launch, None when the launch reaches none."""
        match self.kind:
            case "block":
                blocks = grid[self.block_axis]
                return (blocks - 1) * self.scale if blocks > 0 else None
            case "fixed":
                return self.scale
        bound = shapes[self.over][self.over_axis]
        if bound <= self.scale:
            return None
        return self.scale + (bound - self.scale - 1) // self.step * self.step
