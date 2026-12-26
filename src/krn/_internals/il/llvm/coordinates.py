from collections.abc import Sequence

from ....compiler.dtypes import Dtype
from ....errors import Span
from .dialect import AXES
from .family import Family
from .operand import Operand

CLOCKS = {"thread.clock": "i32", "thread.clock64": "i64", "thread.globaltimer": "i64"}
MASKS = {
    "warp.active_mask": "activemask",
    **{
        f"warp.lanemask_{relation}": f"read.ptx.sreg.lanemask.{relation}" for relation in ("lt", "le", "eq", "ge", "gt")
    },
}


class Coordinates(Family):
    """Prints where a thread runs: its ranks, its warp's lane masks and its clocks."""

    names = frozenset({*CLOCKS, *MASKS})

    def _linear(self, scope: str, extent: str) -> str:
        """The linear index of the thread or block along its three axes, in 32 bits."""
        x, y, z = (self._register(scope, axis) for axis in AXES)
        width, depth = self._register(extent, "x"), self._register(extent, "y")
        row = self.function.compute(f"mul i32 {y}, {width}")
        plane = self.function.compute(f"mul i32 {z}, {width}")
        plane = self.function.compute(f"mul i32 {plane}, {depth}")
        partial = self.function.compute(f"add i32 {x}, {row}")
        return self.function.compute(f"add i32 {partial}, {plane}")

    def _register(self, name: str, axis: str) -> str:
        return self.function.dialect.sreg(self.function, name, axis)

    def block_rank(self) -> str:
        """The rank of the block in the grid: x + y * nctaid.x + z * nctaid.x * nctaid.y."""
        return self._linear("ctaid", "nctaid")

    def lane(self) -> str:
        """The lane of the thread in its warp."""
        return self.function.compute(f"urem i32 {self.thread_rank()}, {self.function.dialect.target.warp_size}")

    def thread_rank(self) -> str:
        """The rank of the thread in its block: x + y * ntid.x + z * ntid.x * ntid.y."""
        return self._linear("tid", "ntid")

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        """One of `CLOCKS`, or one of `MASKS` as the 64-bit value of the same lanes."""
        if name in CLOCKS:
            register = name.removeprefix("thread.")
            return self.function.call(f"llvm.nvvm.read.ptx.sreg.{register}", CLOCKS[name], ())
        mask = self.function.call(f"llvm.nvvm.{MASKS[name]}", "i32", ())
        return self.function.compute(f"zext i32 {mask} to i64")

    def warp(self) -> str:
        """The rank of the thread's warp in its block."""
        return self.function.compute(f"udiv i32 {self.thread_rank()}, {self.function.dialect.target.warp_size}")
