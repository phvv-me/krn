from ....compiler.dtypes import I32, U1, U32
from ....facts.targets import AMD
from .. import ops
from ..builder import Builder
from ..values import Value
from .shared import VOTE_MODES, convert, emit, emit_void, flag, member_mask, shuffled
from .table import Site, row


def _mask(b: Builder, op: ops.Op, site: Site) -> Value:
    named = getattr(op, "mask", None)
    return member_mask(b, site.threads, site.target.warp_size) if named is None else convert(b, named, I32)


@row(ops.Shuffle, "amd.ds_bpermute", AMD, note="ds_bpermute by words; the clamp is PTX's encoding of the width")
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    return shuffled(b, op, site, "amd.ds_bpermute")


@row(ops.Ballot, "amd.ballot", AMD, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    mask_bits = emit(b, "amd.ballot", U32, _mask(b, op, site), flag(b, op.pred), mode="ballot")
    return (convert(b, mask_bits, op.results[0].type),)


@row(ops.Vote, "amd.ballot.vote", AMD, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    return (emit(b, "amd.ballot", U1, _mask(b, op, site), flag(b, op.pred), mode=VOTE_MODES[op.kind]),)


@row(ops.Barrier, "amd.wave_barrier", AMD, variants={"group"})
def _barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    """A wavefront's lanes run in lockstep, so a barrier among any of them orders their memory alone."""
    emit_void(b, "amd.wave_barrier")
    return ()


@row(ops.Intrinsic, "amd.ocml", AMD, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by ocml, `__ocml_<name>_f32`, AMD's device library, which the hip backend links."""
    return (emit(b, "amd.ocml", op.results[0].type, *op.args, function=op.name.removeprefix("libm.")),)
