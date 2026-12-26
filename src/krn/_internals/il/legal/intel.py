from ....compiler.dtypes import U1, U32
from ....errors import TargetError
from ....facts.targets import Intel
from .. import ops
from ..builder import Builder
from ..ops import Op
from ..values import Value
from .shared import VOTE_MODES, convert, emit, emit_void, flag, libm, shuffled
from .table import Site, row

PARTIAL = "a SPIR-V sub-group operation covers the lanes that reach it, and this one names a partial member mask"
WHOLE = "name no mask, or every lane of the sub-group, and keep the lanes that should not vote out with a branch"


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
    return shuffled(b, op, site, "intel.shuffle")


@row(ops.Ballot, "intel.ballot", Intel, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    _whole(op, site, "a sub-group ballot under a partial member mask")
    return (convert(b, emit(b, "intel.vote", U32, flag(b, op.pred), mode="ballot"), op.results[0].type),)


@row(ops.Vote, "intel.vote", Intel, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    _whole(op, site, f"a sub-group {op.kind} under a partial member mask")
    return (emit(b, "intel.vote", U1, flag(b, op.pred), mode=VOTE_MODES[op.kind]),)


@row(ops.Barrier, "intel.subgroup_barrier", Intel, variants={"group"})
def _barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    _whole(op, site, "warp.sync")
    emit_void(b, "intel.subgroup_barrier")
    return ()


libm("intel.libm", Intel)
