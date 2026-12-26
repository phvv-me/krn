from collections.abc import Mapping, Sequence

from ..llvm.function import Function
from ..llvm.operand import Operand
from .spellings import Attr, spells

WAVE = 32


def _wave32(function: Function, feature: str) -> None:
    target = function.dialect.target
    if target.warp_size != WAVE:
        raise function.dialect.refuse(
            feature,
            f"the amdgpu printer spells the collectives of a 32-lane wavefront, and {target.arch} runs 64",
            "launch on a wave32 card such as gfx1201, or reduce through block-shared memory",
        )


@spells("amd.ds_bpermute")
def _shuffle(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """`ds_bpermute` reads any lane of the wavefront by its byte address, so each mode is its source lane in the segment
    that the clamp names (PTX's encoding), and a source outside the segment keeps the lane's own value."""
    _wave32(function, "a wavefront shuffle")
    x, lane, clamp = operands
    own = function.invoke("llvm.amdgcn.mbcnt.lo", "i32", (("i32", "-1"), ("i32", "0")))
    spare = function.compute(f"and i32 {function.compute(f'lshr i32 {clamp.text}, 8')}, {WAVE - 1}")
    segment = function.compute(f"xor i32 {spare}, {WAVE - 1}")
    position = function.compute(f"and i32 {own}, {segment}")
    match attrs["mode"]:
        case "idx":
            base = function.compute(f"and i32 {own}, {spare}")
            source = function.compute(f"or i32 {base}, {function.compute(f'and i32 {lane.text}, {segment}')}")
            inside = "true"
        case "down":
            source = function.compute(f"add i32 {own}, {lane.text}")
            inside = function.compute(f"icmp ule i32 {function.compute(f'add i32 {position}, {lane.text}')}, {segment}")
        case "up":
            source = function.compute(f"sub i32 {own}, {lane.text}")
            inside = function.compute(f"icmp uge i32 {position}, {lane.text}")
        case _:
            source = function.compute(f"xor i32 {own}, {lane.text}")
            same = function.compute(f"and i32 {source}, {spare}")
            inside = function.compute(f"icmp eq i32 {same}, {function.compute(f'and i32 {own}, {spare}')}")
    address = function.compute(f"shl i32 {function.compute(f'and i32 {source}, {WAVE - 1}')}, 2")
    moved = function.invoke("llvm.amdgcn.ds.bpermute", "i32", (("i32", address), ("i32", x.text)))
    return function.compute(f"select i1 {inside}, i32 {moved}, i32 {x.text}")


def _ballot(function: Function, mask: str, flag: str) -> str:
    ballot = function.invoke("llvm.amdgcn.ballot.i32", "i32", (("i1", flag),))
    return ballot if mask == "-1" else function.compute(f"and i32 {ballot}, {mask}")


@spells("amd.ballot")
def _vote(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """The ballot of the lanes under the member mask: `all` is the ballot of the negated flags being empty, `any` the
    ballot being non-empty, and `uni` either."""
    mode = attrs["mode"]
    _wave32(function, f"a wavefront {mode}")
    mask, pred = operands
    if mode == "ballot":
        return _ballot(function, mask.text, pred.text)
    if mode == "any":
        return function.compute(f"icmp ne i32 {_ballot(function, mask.text, pred.text)}, 0")
    negated = function.compute(f"xor i1 {pred.text}, true")
    none_false = function.compute(f"icmp eq i32 {_ballot(function, mask.text, negated)}, 0")
    if mode == "all":
        return none_false
    none_true = function.compute(f"icmp eq i32 {_ballot(function, mask.text, pred.text)}, 0")
    return function.compute(f"or i1 {none_true}, {none_false}")


@spells("amd.wave_barrier")
def _barrier(function: Function, attrs: Mapping[str, Attr], operands: Sequence[Operand]) -> str:
    """A wavefront's lanes run together, so its barrier orders memory alone."""
    function.emit('fence syncscope("wavefront") release')
    function.call("llvm.amdgcn.wave.barrier", "void", ())
    function.emit('fence syncscope("wavefront") acquire')
    return ""
