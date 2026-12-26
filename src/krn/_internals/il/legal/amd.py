from typing import ClassVar

from ....compiler.dtypes import I32, U1, U32
from ....facts.targets import AMD
from ...dataclass import node
from .. import ops
from ..builder import Builder
from ..ops import VendorOp, VoteKind
from ..values import Value
from .shared import convert, emit, emit_void, flag, member_mask, shuffled
from .table import Site, row

VOTE_MODES = {VoteKind.ALL: "all", VoteKind.ANY: "any", VoteKind.EQ: "uni"}


@node
class AMDShuffle(VendorOp):
    """`ds_bpermute`: each lane reads the 32-bit word `x` of the lane that `mode`, `lane` and `clamp` (PTX's encoding of
    the segment) name, or keeps its own outside the segment."""

    mnemonic: ClassVar[str] = "amd.ds_bpermute"

    mode: str
    x: Value
    lane: Value
    clamp: Value


@node
class AMDVote(VendorOp):
    """The ballot of the lanes of `mask` whose `pred` holds: `ballot` is its i32 mask, and `all`, `any` and `uni` an
    i1."""

    mnemonic: ClassVar[str] = "amd.ballot"

    mode: str
    mask: Value
    pred: Value


@node
class AMDWaveBarrier(VendorOp):
    """`wave_barrier` between a release and an acquire of the wavefront."""

    mnemonic: ClassVar[str] = "amd.wave_barrier"


@node
class AMDOcml(VendorOp):
    """A libm function of a float by AMD's device library, `__ocml_<function>_f<bits>`."""

    mnemonic: ClassVar[str] = "amd.ocml"

    function: str
    args: tuple[Value, ...]


def _mask(b: Builder, op: ops.Op, site: Site) -> Value:
    named = getattr(op, "mask", None)
    return member_mask(b, site.threads, site.target.warp_size) if named is None else convert(b, named, I32)


@row(ops.Shuffle, "amd.ds_bpermute", AMD, note="ds_bpermute by words; the clamp is PTX's encoding of the width")
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    return shuffled(b, op, site, AMDShuffle)


@row(ops.Ballot, "amd.ballot", AMD, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    mask_bits = emit(b, AMDVote, U32, "ballot", _mask(b, op, site), flag(b, op.pred))
    return (convert(b, mask_bits, op.results[0].type),)


@row(ops.Vote, "amd.ballot.vote", AMD, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    return (emit(b, AMDVote, U1, VOTE_MODES[op.kind], _mask(b, op, site), flag(b, op.pred)),)


@row(ops.Barrier, "amd.wave_barrier", AMD, variants={"group"})
def _barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    """A wavefront's lanes run in lockstep, so a barrier among any of them orders their memory alone."""
    emit_void(b, AMDWaveBarrier)
    return ()


@row(ops.Intrinsic, "amd.ocml", AMD, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by ocml, `__ocml_<name>_f32`, AMD's device library, which the hip backend links."""
    return (emit(b, AMDOcml, op.results[0].type, op.name.removeprefix("libm."), op.args),)
