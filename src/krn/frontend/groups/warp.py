from ..._internals.operation import (
    Group,
    collective,
    declaration,
    missing,
    native,
    operation,
    overload,
    refuse,
)
from ...compiler.contract import Reproducibility
from ...compiler.dtypes import BF16, F16, F32, F64, I32, INTEGERS, U1, U8, U16, U32, Dtype, sint
from ...facts.targets import AMD, CPU, NV, Apple, Intel
from ...types.numbers.integer import Integer, i32, u1, u32
from ...types.numbers.scalar import Scalar
from ..declarations import intercepted_by_capture, native_only
from ..scopes import Mask
from . import cg


def size() -> int:
    """Lanes per warp, a capture-time constant of the target."""
    intercepted_by_capture("warp.size")


def lane() -> u32:
    """Linear block thread rank modulo the warp size."""
    intercepted_by_capture("warp.lane")


def index() -> u32:
    """Index of this warp inside its block."""
    intercepted_by_capture("warp.index")


def sync(mask: Mask | None = None, width: int = 1) -> None:
    """A barrier for the lanes in `mask`."""
    intercepted_by_capture("warp.sync")


def active_mask() -> Mask:
    """The lanes that are executing this instruction now."""
    intercepted_by_capture("warp.active_mask")


def ballot(predicate: u1 | bool, mask: Mask | None = None) -> Mask:
    """A mask with bit `i` set where lane `i` of `mask` has `predicate` true."""
    intercepted_by_capture("warp.ballot")


def all(predicate: u1 | bool, mask: Mask | None = None) -> bool:
    intercepted_by_capture("warp.all")


def any(predicate: u1 | bool, mask: Mask | None = None) -> bool:
    intercepted_by_capture("warp.any")


def shfl[T: Scalar](x: T, src: int | Integer, width: int | None = None, mask: Mask | None = None) -> T:
    """Read `src % width` within this lane's segment; width defaults to the warp size. Broadcast: every lane that names
    the same `src` receives the same `x`."""
    intercepted_by_capture("warp.shfl")


def shfl_up[T: Scalar](x: T, delta: int | Integer, width: int | None = None, mask: Mask | None = None) -> T:
    """The `x` of lane `lane - delta`; a source outside the width segment returns its own `x`."""
    intercepted_by_capture("warp.shfl_up")


def shfl_down[T: Scalar](x: T, delta: int | Integer, width: int | None = None, mask: Mask | None = None) -> T:
    """The `x` of lane `lane + delta`; a source outside the width segment returns its own `x`."""
    intercepted_by_capture("warp.shfl_down")


def shfl_xor[T: Scalar](x: T, lane_mask: int | Integer, width: int | None = None, mask: Mask | None = None) -> T:
    """Butterfly within width segments; a source outside the segment returns this lane's `x`."""
    intercepted_by_capture("warp.shfl_xor")


def match_any[T: Scalar](x: T, mask: Mask | None = None) -> Mask:
    """The lanes of `mask` whose `x` has this lane's bit pattern, so +0.0 and -0.0 differ and a NaN matches only its own
    payload."""
    intercepted_by_capture("warp.match_any")


_SIMD_INTEGERS: dict[Dtype, str] = {
    U32: "u.i32",
    I32: "s.i32",
    U16: "u.i16",
    sint(16): "s.i16",
    U8: "u.i8",
    sint(8): "s.i8",
}


@native(
    Apple,
    collective=True,
    impure=True,
    air={dtype: f"air.simd_sum.{suffix}" for dtype, suffix in _SIMD_INTEGERS.items()},
)
@native(
    Apple,
    collective=True,
    impure=True,
    reproducibility=frozenset({Reproducibility.NATIVE}),
    air={F32: "air.simd_sum.f32", F16: "air.simd_sum.f16"},
)
@collective(Group.WARP)
@operation
def sum[T: Scalar](x: T) -> T:
    """Total of `x` over the lanes, in every lane: one instruction where the target sums the type in one (floats only
    under reproducibility native), else a butterfly of shuffles on the targets that have them."""
    return cg.warp_sum(x)


@missing(instead="call krn.warp.sum, which takes this form on NVIDIA sm_80 and later for 32-bit integers")
@native(
    NV,
    minimum=NV[80],
    collective=True,
    impure=True,
    nvvm={(I32, U32): "llvm.nvvm.redux.sync.add", (U32, U32): "llvm.nvvm.redux.sync.add"},
)
@collective(Group.WARP)
@declaration
def _redux_add[T: Scalar](x: T, mask: u32) -> T:
    """Total of `x` over the lanes of `mask`, in each of them, for the 32-bit integers. The mask is always a u32, the
    32-bit word the instruction takes, whatever the signedness of `x`."""
    native_only("warp._redux_add")


@overload(sum)
def _sum_of_flags(x: u1) -> i32:
    """The lanes whose flag is set, counted."""
    return sum(i32(x))


@overload(sum, NV, minimum=NV[80])
def _sum_nv_signed(x: i32):
    """The lanes executing the call, so a partial warp names its own lanes and not the ones it lacks: a full mask names
    lanes that never execute, which PTX leaves undefined."""
    return _redux_add(x, u32(active_mask()))


@overload(sum, NV, minimum=NV[80])
def _sum_nv_unsigned(x: u32):
    return _redux_add(x, u32(active_mask()))


_SUMMABLE = (INTEGERS - {U1}) | {F16, BF16, F32, F64}
refuse(
    sum,
    CPU,
    operands=_SUMMABLE,
    reason="warp.sum over the CPU's one-lane warp is each lane's own value, but the sum of every other target is the "
    "32-lane tree, and the CPU has no 32-lane warp to sum over",
    instead="sum the tensor with `x.sum()` under reproducibility=portable, which runs the canonical 32-lane tree on "
    "the CPU, or launch the kernel on a GPU",
)


@operation
def scan_order[T: Scalar](x: T) -> T:
    """The operand of a tile or block scan."""
    return x


@operation
def block_scan_order[T: Scalar](x: T) -> T:
    """The operand of a pair, reverse or sub-warp scan, unchanged: its warps (or active lanes) carry partial results in
    launch order, so a float operand of one under reproducibility=portable is refused on every target."""
    return x


refuse(
    block_scan_order,
    NV,
    AMD,
    Apple,
    CPU,
    Intel,
    operands=frozenset({F16, BF16, F32, F64}),
    reproducibility=frozenset({Reproducibility.PORTABLE}),
    reason="a floating pair, reverse or sub-warp scan under reproducibility=portable carries its warps' partial "
    "results in launch order, so it has no canonical order",
    instead="scan a tile of a warp, whose tree is canonical, or use integers, which are exact in any order",
)
