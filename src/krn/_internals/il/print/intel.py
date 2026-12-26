from collections.abc import Mapping, Sequence

from ..llvm.dialect import SPIRV_SHUFFLE, SPIRV_SUBGROUP, control_barrier
from ..llvm.function import Function
from ..llvm.operand import Operand
from .spellings import Attr, spells

BALLOT = "_Z29__spirv_GroupNonUniformBallotib"
LANE = "_Z40__spirv_BuiltInSubgroupLocalInvocationIdv"
LANE_BITS = 31
VOTES = {
    "all": "_Z26__spirv_GroupNonUniformAllib",
    "any": "_Z26__spirv_GroupNonUniformAnyib",
    "uni": "_Z31__spirv_GroupNonUniformAllEqualib",
}


def _source(function: Function, mode: str, own: str, lane: str, spare: str, segment: str) -> tuple[str, str]:
    """The source lane of a shuffle of `mode` within its segment, and the i1 that it lies inside.

    The segment is `warp - spare` lanes wide. `idx` reads the lane its operand names in the segment, `down` and `up` the
    lane `lane` above and below, and `bfly` the lane `lane` has its bits xored with, when that stays in the segment. PTX
    reads 5 bits of that operand, so a target of 16 lanes finds a lane past its warp outside."""
    if mode == "idx":
        base = function.compute(f"and i32 {own}, {spare}")
        offset = function.compute(f"and i32 {lane}, {segment}")
        return function.compute(f"or i32 {base}, {offset}"), "true"
    position = function.compute(f"and i32 {own}, {segment}")
    if mode == "down":
        source = function.compute(f"add i32 {own}, {lane}")
        reach = function.compute(f"add i32 {position}, {lane}")
        return source, function.compute(f"icmp ule i32 {reach}, {segment}")
    if mode == "up":
        source = function.compute(f"sub i32 {own}, {lane}")
        return source, function.compute(f"icmp uge i32 {position}, {lane}")
    flipped = function.compute(f"and i32 {lane}, {LANE_BITS}")
    return function.compute(f"xor i32 {own}, {lane}"), function.compute(f"icmp ule i32 {flipped}, {segment}")


@spells("intel.shuffle")
def _shuffle(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """One `OpGroupNonUniformShuffle` from the lane the mode names inside the lane's segment, which reaches any lane of
    the sub-group; a source outside the segment keeps the lane's own value, as CUDA's shuffle does."""
    x, lane, clamp = operands
    last = function.dialect.target.warp_size - 1
    own = function.call(LANE, "i32", ())
    spare = function.compute(f"and i32 {function.compute(f'lshr i32 {clamp.text}, 8')}, {last}")
    segment = function.compute(f"xor i32 {spare}, {last}")
    source, inside = _source(function, str(attrs["mode"]), own, lane.text, spare, segment)
    index = function.compute(f"and i32 {source}, {last}")
    moved = function.invoke(SPIRV_SHUFFLE, "i32", (("i32", str(SPIRV_SUBGROUP)), ("i32", x.text), ("i32", index)))
    return function.compute(f"select i1 {inside}, i32 {moved}, i32 {x.text}")


@spells("intel.vote")
def _vote(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """A vote of the whole sub-group. The ballot's first word holds the lanes of a sub-group of up to 32."""
    (pred,) = operands
    mode, scope = str(attrs["mode"]), ("i32", str(SPIRV_SUBGROUP))
    if mode == "ballot":
        words = function.invoke(BALLOT, "<4 x i32>", (scope, ("i1", pred.text)))
        return function.compute(f"extractelement <4 x i32> {words}, i64 0")
    return function.invoke(VOTES[mode], "i1", (scope, ("i1", pred.text)))


@spells("intel.subgroup_barrier")
def _barrier(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    control_barrier(function, SPIRV_SUBGROUP)
    return ""
