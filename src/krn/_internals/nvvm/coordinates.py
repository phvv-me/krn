"""Reads the coordinates that the IR names as `Intrinsic` nodes with no operands: the axes of the thread, block and
grid, the ranks and counts the catalog defines over them, the warp's lane and index, the lane masks, the cluster's ranks
and axes, and the clocks. An axis is one
`llvm.nvvm.read.ptx.sreg.*` register. Ranks are linear over the axes, x fastest; a 64-bit name widens its 32-bit parts
before it multiplies."""

from krn.errors import Span, TargetError

from .function import Function
from .llvm_type import TARGET

SREG = {
    "thread.index": "tid",
    "block.index": "ctaid",
    "block.dim": "ntid",
    "grid.dim": "nctaid",
    "cluster.block_index": "clusterid",
    "cluster.dim_blocks": "nclusterid",
}
AXES = ("x", "y", "z")
LANEMASKS = ("lt", "le", "eq", "ge", "gt")
NO_LOWERING = "the NVVM printer has no lowering for this coordinate yet"


def warp_lanes(function: Function) -> int:
    """The lanes of the target's warp, the width of its lockstep group."""
    return function.dialect.target.warp_size


def warp_shift(function: Function) -> int:
    """The shift that turns a thread's rank into its warp's index."""
    return warp_lanes(function).bit_length() - 1


class Coordinates:
    """Prints the coordinate reads of one function and returns the SSA name of each value."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def value(self, name: str, span: Span | None) -> str:
        head, _, axis = name.rpartition(".")
        if head in SREG and axis in AXES:
            return self._sreg(SREG[head], axis)
        match name:
            case "warp.lane":
                return self.function.compute(f"urem i32 {self._rank()}, {self._warp()}")
            case "warp.index":
                return self.function.compute(f"udiv i32 {self._rank()}, {self._warp()}")
            case "warp.size":
                return self._warp()
            case "warp.active_mask":
                return self._widen(self.function.call("llvm.nvvm.activemask", "i32", ()))
            case "block.thread_rank":
                return self._rank()
            case "block.num_threads":
                return self._threads()
            case "grid.block_rank":
                return self._block_rank()
            case "grid.num_blocks":
                return self._blocks()
            case "grid.thread_rank":
                return self._grid_rank()
            case "grid.num_threads":
                return self.function.compute(f"mul i64 {self._widen(self._blocks())}, {self._widen(self._threads())}")
            case "cluster.block_rank":
                return self.function.call("llvm.nvvm.read.ptx.sreg.cluster.ctarank", "i32", ())
            case "cluster.num_blocks":
                return self.function.call("llvm.nvvm.read.ptx.sreg.cluster.nctarank", "i32", ())
            case "thread.clock":
                return self.function.call("llvm.nvvm.read.ptx.sreg.clock", "i32", ())
            case "thread.clock64":
                return self.function.call("llvm.nvvm.read.ptx.sreg.clock64", "i64", ())
            case "thread.globaltimer":
                return self.function.call("llvm.nvvm.read.ptx.sreg.globaltimer", "i64", ())
        if name.startswith("warp.lanemask_") and name.removeprefix("warp.lanemask_") in LANEMASKS:
            register = f"lanemask.{name.removeprefix('warp.lanemask_')}"
            return self._widen(self.function.call(f"llvm.nvvm.read.ptx.sreg.{register}", "i32", ()))
        raise TargetError(
            f"the {name} intrinsic",
            TARGET,
            NO_LOWERING,
            "read the position from an `items` or `tiles` loop, which this target lowers",
            span=span,
        )

    def _sreg(self, register: str, axis: str) -> str:
        return self.function.dialect.sreg(self.function, register, axis)

    def _warp(self) -> str:
        return str(warp_lanes(self.function))

    def _rank(self) -> str:
        """The linear thread rank inside the block: x + y * ntid.x + z * ntid.x * ntid.y."""
        return self._linear("tid", "ntid")

    def _block_rank(self) -> str:
        """The linear block rank inside the grid: x + y * nctaid.x + z * nctaid.x * nctaid.y."""
        return self._linear("ctaid", "nctaid")

    def _linear(self, scope: str, extent: str) -> str:
        """The linear index of the thread or block along its three axes, in 32 bits."""
        x, y, z = (self._sreg(scope, axis) for axis in AXES)
        width, depth = self._sreg(extent, "x"), self._sreg(extent, "y")
        row = self.function.compute(f"mul i32 {y}, {width}")
        plane = self.function.compute(f"mul i32 {z}, {width}")
        plane = self.function.compute(f"mul i32 {plane}, {depth}")
        partial = self.function.compute(f"add i32 {x}, {row}")
        return self.function.compute(f"add i32 {partial}, {plane}")

    def _threads(self) -> str:
        """The threads of a block, ntid.x * ntid.y * ntid.z, in 32 bits."""
        return self._product("ntid")

    def _blocks(self) -> str:
        """The blocks of a grid, nctaid.x * nctaid.y * nctaid.z, in 32 bits."""
        return self._product("nctaid")

    def _product(self, extent: str) -> str:
        total = self._sreg(extent, "x")
        for axis in AXES[1:]:
            total = self.function.compute(f"mul i32 {total}, {self._sreg(extent, axis)}")
        return total

    def _grid_rank(self) -> str:
        """The global thread rank: block_rank * block threads + thread rank, in 64 bits."""
        row = self.function.compute(f"mul i64 {self._widen(self._block_rank())}, {self._widen(self._threads())}")
        return self.function.compute(f"add i64 {row}, {self._widen(self._rank())}")

    def _widen(self, value: str) -> str:
        """A 32-bit unsigned coordinate or count as the 64-bit value of the same number."""
        return self.function.compute(f"zext i32 {value} to i64")
