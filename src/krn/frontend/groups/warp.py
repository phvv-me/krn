"""The warp: the lockstep group of lanes, 32 on NVIDIA and Apple and 64 on AMD CDNA.

`size()` is a capture-time constant of the target, so one source covers both widths, and masks are always 64-bit
(`Mask`). A `mask` left out means every lane of the warp, and a `width` left out means the whole warp; a smaller power
of two makes sub-warp segments, as in CUDA's shuffle-xor, which takes the mask, the value, the lane mask and the
width. Bodies are signature-only: the lowering per target is in `catalog.py`, and the sub-warp groups of `cg` are
built from these functions. The collectives `sum`, `exclusive_sum`, `argmax` and `argmin` are operations whose bodies
are the kernels of `cg` over the shuffles, so the CPU and Intel targets, which have none, refuse them. `sum` prints one
instruction where the target has it: `simd_sum` on Apple for integers of 8 to 32 bits, which wrap at the width as the
butterfly does, and for floats of 16 and 32 bits under `reproducibility=native`; `redux.sync` on NVIDIA from sm_80 for
32-bit integers. `exclusive_sum` prints `simd_prefix_exclusive_sum` on Apple for the same integers.

`warp.sum` is a device-semantics operation: its lane width is the target's warp size. A portable reduction never uses
its tree; it uses the canonical reduction tree of `targets.REDUCTION_WARP`, a fixed 32-lane tree over the elements
that every target emits, the CPU included, as a software tree (`reduce-canonical`).
"""

from krn._internals.operation import (
    NO_SHUFFLE,
    NO_SHUFFLE_INSTEAD,
    Group,
    at_least,
    collective,
    declaration,
    missing,
    native,
    operation,
    refuse,
    specialize,
)
from krn.compiler.contract import Reproducibility
from krn.compiler.dtypes import BF16, F16, F32, F64, I32, INTEGERS, U1, U8, U16, U32, Dtype, sint
from krn.facts.targets import AMD, CPU, NV, Apple, Intel
from krn.types.numbers.integer import Integer, u1, u32
from krn.types.numbers.scalar import Scalar

from ..declarations import intercepted_by_capture, native_only
from ..scopes import Mask
from . import cg

__all__ = [
    "active_mask",
    "all",
    "any",
    "argmax",
    "argmin",
    "ballot",
    "eq",
    "exclusive_sum",
    "index",
    "lane",
    "lanemask_eq",
    "lanemask_ge",
    "lanemask_gt",
    "lanemask_le",
    "lanemask_lt",
    "match_all",
    "match_any",
    "shfl",
    "shfl_down",
    "shfl_up",
    "shfl_xor",
    "size",
    "sum",
    "sync",
]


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
    """A barrier for the lanes in `mask`. A `width` above 1 publishes shared-memory writes inside each aligned tile of
    `width` lanes, on the promise that every lane of each such tile reaches this barrier with `mask` holding the whole
    tile, as `cg.tiled_partition` makes true. The shared-memory checks take the promise as given, so a mask that leaves
    a tile's lanes out passes `width=1`, which orders a lane only with itself."""
    intercepted_by_capture("warp.sync")


def active_mask() -> Mask:
    """The lanes that are executing this instruction now."""
    intercepted_by_capture("warp.active_mask")


def ballot(predicate: u1 | bool, mask: Mask | None = None) -> Mask:
    """A mask with bit `i` set where lane `i` of `mask` has `predicate` true."""
    intercepted_by_capture("warp.ballot")


def all(predicate: u1 | bool, mask: Mask | None = None) -> u1:
    intercepted_by_capture("warp.all")


def any(predicate: u1 | bool, mask: Mask | None = None) -> u1:
    intercepted_by_capture("warp.any")


def eq(predicate: u1 | bool, mask: Mask | None = None) -> u1:
    """Whether `predicate` has the same value in every lane of `mask`."""
    intercepted_by_capture("warp.eq")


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


def match_all[T: Scalar](x: T, mask: Mask | None = None) -> tuple[Mask, u1]:
    """`(mask, True)` when every lane of `mask` has the same bit pattern of `x`, `(0, False)` otherwise."""
    intercepted_by_capture("warp.match_all")


_SIMD_INTEGERS: dict[Dtype, str] = {
    U32: "u.i32",
    I32: "s.i32",
    U16: "u.i16",
    sint(16): "s.i16",
    U8: "u.i8",
    sint(8): "s.i8",
}  # the suffix of each integer width that the Apple `simd_sum` and `simd_prefix_exclusive_sum` names take


@native(
    Apple,
    collective=True,
    impure=True,
    air={dtype: f"air.simd_sum.{suffix}" for dtype, suffix in _SIMD_INTEGERS.items()},
)
# Native only: the hardware float sum adds in the pairwise order of offsets 1 to 16, which differs from the butterfly in
# the last bits, and repeatable and portable pin an order, so they keep the butterfly (CONTRIBUTING rule 13).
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
    minimum=at_least(NV, "sm_80"),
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


@specialize(sum, NV, minimum=at_least(NV, "sm_80"), operands=frozenset({I32}))
def _sum_nv_signed[T: Scalar](x: T) -> T:
    """The lanes executing the call, so a partial warp names its own lanes and not the ones it lacks: a full mask names
    lanes that never execute, which PTX leaves undefined."""
    together = cg.coalesced_threads()
    return _redux_add(x, u32(together.members))


@specialize(sum, NV, minimum=at_least(NV, "sm_80"), operands=frozenset({U32}))
def _sum_nv_unsigned[T: Scalar](x: T) -> T:
    together = cg.coalesced_threads()
    return _redux_add(x, u32(together.members))


@native(
    Apple,
    collective=True,
    impure=True,
    air={dtype: f"air.simd_prefix_exclusive_sum.{suffix}" for dtype, suffix in _SIMD_INTEGERS.items()},
)
@collective(Group.WARP)
@operation
def exclusive_sum[T: Integer](x: T) -> T:
    """Lane `i` receives the sum of the lanes below it; lane 0 receives 0."""
    return cg.warp_exclusive_sum(x)


@collective(Group.WARP)
@operation
def argmax[T: Scalar](value: T, index: u32) -> tuple[T, u32]:
    """The largest `value` over the lanes and the lowest `index` that holds it, in every lane. A NaN ranks above every
    number, so the lowest index among the NaN lanes wins when one exists (numpy's convention)."""
    return cg.warp_argmax(value, index)


@collective(Group.WARP)
@operation
def argmin[T: Scalar](value: T, index: u32) -> tuple[T, u32]:
    """The smallest `value` over the lanes and the lowest `index` that holds it, in every lane. A NaN ranks below every
    number, so the lowest index among the NaN lanes wins when one exists (numpy's argmin, which also returns a NaN)."""
    return cg.warp_argmin(value, index)


# the operands warp.sum takes: integers other than bool, and floats
_SUMMABLE = (INTEGERS - {U1}) | {F16, BF16, F32, F64}
refuse(
    sum,
    NV,
    AMD,
    Apple,
    CPU,
    Intel,
    operands=frozenset({U1}),
    reason="warp.sum takes integers and floats, not bool: the operand is u1 (bool) on this target",
    instead="convert the operand to an integer first and sum that, `warp.sum(x.to(T.u32))`, or count the set lanes "
    "with `popc(warp.ballot(x))`",
)
refuse(sum, Intel, operands=_SUMMABLE, reason=NO_SHUFFLE, instead=NO_SHUFFLE_INSTEAD)
refuse(
    sum,
    CPU,
    operands=_SUMMABLE,
    reason="warp.sum over the CPU's one-lane warp is each lane's own value, but the sum of every other target is the "
    "32-lane tree, and the CPU has no 32-lane warp to sum over",
    instead="sum the tensor with `x.sum()` under reproducibility=portable, which runs the canonical 32-lane tree on "
    "the CPU, or launch the kernel on a GPU",
)
refuse(exclusive_sum, Intel, reason=NO_SHUFFLE, instead=NO_SHUFFLE_INSTEAD)
refuse(argmax, Intel, reason=NO_SHUFFLE, instead=NO_SHUFFLE_INSTEAD)
refuse(argmin, Intel, reason=NO_SHUFFLE, instead=NO_SHUFFLE_INSTEAD)
# the CPU's one-lane warp answers each lane with its own value, which is not the 32-lane result of the other targets
ONE_LANE = (
    "warp.{} over the CPU's one-lane warp is each lane's own value, but on every other target it combines 32 lanes, "
    "and the CPU has no 32-lane warp to combine"
)
ONE_LANE_INSTEAD = (
    "reduce the tensor on the host or with a whole-tensor reduction under reproducibility=portable, or launch the "
    "kernel on a GPU"
)
refuse(exclusive_sum, CPU, reason=ONE_LANE.format("exclusive_sum"), instead=ONE_LANE_INSTEAD)
refuse(argmax, CPU, reason=ONE_LANE.format("argmax"), instead=ONE_LANE_INSTEAD)
refuse(argmin, CPU, reason=ONE_LANE.format("argmin"), instead=ONE_LANE_INSTEAD)


@operation
def scan_order[T: Scalar](x: T) -> T:
    """The operand of a tile or block scan. Under reproducibility=portable a float operand is admitted or refused where
    its scan method names the operator, by the check that shares the reduction admission (`capture.refuse_portable_scan`
    and `capture.canonical_refusal`), so a sum and a scan of one operator admit the same targets."""
    return x


@operation
def block_scan_order[T: Scalar](x: T) -> T:
    """The operand of a pair, reverse or sub-warp scan, unchanged: its warps (or active lanes) carry partial results in
    launch order, so a float operand of one under reproducibility=portable is refused on every target. A block's
    inclusive scan takes `scan_order` instead, since its groups of 32 have the canonical tree."""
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


def lanemask_lt() -> Mask:
    """Mask of the lanes below the calling lane."""
    intercepted_by_capture("warp.lanemask_lt")


def lanemask_le() -> Mask:
    """Mask of the lanes at or below the calling lane."""
    intercepted_by_capture("warp.lanemask_le")


def lanemask_eq() -> Mask:
    """Mask of the lanes equal to the calling lane."""
    intercepted_by_capture("warp.lanemask_eq")


def lanemask_ge() -> Mask:
    """Mask of the lanes at or above the calling lane."""
    intercepted_by_capture("warp.lanemask_ge")


def lanemask_gt() -> Mask:
    """Mask of the lanes above the calling lane."""
    intercepted_by_capture("warp.lanemask_gt")
