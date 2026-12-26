from typing import ClassVar

from ....compiler.dtypes import U1, U32
from ....errors import TargetError
from ....facts.targets import Intel
from ...dataclass import node
from .. import ops
from ..builder import Builder
from ..ops import Op, VendorOp, VoteKind
from ..values import Value
from .shared import convert, emit, emit_void, flag, shuffled
from .table import Site, row

VOTE_MODES = {VoteKind.ALL: "all", VoteKind.ANY: "any", VoteKind.EQ: "uni"}
PARTIAL = "a SPIR-V sub-group operation covers the lanes that reach it, and this one names a partial member mask"
WHOLE = "name no mask, or every lane of the sub-group, and keep the lanes that should not vote out with a branch"


@node
class IntelShuffle(VendorOp):
    """`OpGroupNonUniformShuffle`: each lane reads the 32-bit word `x` of the lane that `mode`, `lane` and `clamp`
    (PTX's encoding of the segment) name, or keeps its own outside the segment."""

    mnemonic: ClassVar[str] = "intel.shuffle"

    mode: str
    x: Value
    lane: Value
    clamp: Value


@node
class IntelVote(VendorOp):
    """`OpGroupNonUniformBallot` and the votes of the sub-group: `ballot` is the i32 mask of the lanes whose `pred`
    holds, and `all`, `any` and `uni` an i1."""

    mnemonic: ClassVar[str] = "intel.vote"

    mode: str
    pred: Value


@node
class IntelSubgroupBarrier(VendorOp):
    """`OpControlBarrier` at sub-group scope, which orders the shared and global memory of the sub-group's lanes."""

    mnemonic: ClassVar[str] = "intel.subgroup_barrier"


@node
class IntelLibm(VendorOp):
    """A libm function of a float by OpenCL.std, the extended instruction set of the driver: `exp` is `_Z3expf`."""

    mnemonic: ClassVar[str] = "intel.libm"

    function: str
    args: tuple[Value, ...]


def _whole(op: Op, site: Site, feature: str) -> None:
    """A collective of a sub-group runs over the lanes that reach it, so a mask that names fewer lanes than the whole
    sub-group has no form here, and is refused by name."""
    named = getattr(op, "mask", None)
    if named is None:
        return
    value = site.consts.get(named)
    if value is None or int(value) & ((1 << site.target.warp_size) - 1) != (1 << site.target.warp_size) - 1:
        raise TargetError(feature, site.target.arch, PARTIAL, WHOLE, span=op.span)


@row(ops.Shuffle, "intel.shuffle", Intel, note="OpGroupNonUniformShuffle by words; the clamp is PTX's encoding")
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    return shuffled(b, op, site, IntelShuffle)


@row(ops.Ballot, "intel.ballot", Intel, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    _whole(op, site, "a sub-group ballot under a partial member mask")
    return (convert(b, emit(b, IntelVote, U32, "ballot", flag(b, op.pred)), op.results[0].type),)


@row(ops.Vote, "intel.vote", Intel, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    _whole(op, site, f"a sub-group {op.kind} under a partial member mask")
    return (emit(b, IntelVote, U1, VOTE_MODES[op.kind], flag(b, op.pred)),)


@row(ops.Barrier, "intel.subgroup_barrier", Intel, variants={"group"})
def _barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    _whole(op, site, "warp.sync")
    emit_void(b, IntelSubgroupBarrier)
    return ()


@row(ops.Math, "intel.math", Intel, variants={"exp", "log"})
def _math(b: Builder, op: ops.Math, site: Site) -> tuple[Value, ...]:
    return (emit(b, IntelLibm, op.results[0].type, op.fn.value, op.args),)


@row(ops.Intrinsic, "intel.libm", Intel, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by OpenCL.std; a name OpenCL.std lacks is refused when printed."""
    return (emit(b, IntelLibm, op.results[0].type, op.name.removeprefix("libm."), op.args),)
