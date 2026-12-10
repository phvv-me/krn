from ....compiler.ir import Fn
from ....facts.targets import CPU
from .. import ops
from ..builder import Builder
from ..ops import CastKind
from ..values import Value
from .nodes import HostLibm
from .shared import FAST_NAMES, emit, flag, precise
from .table import Site, row


@row(ops.Shuffle, "host.lane", CPU, note="a one-lane warp reads its own value for any source lane, width and clamp")
def _shuffle(b: Builder, op: ops.Shuffle, site: Site) -> tuple[Value, ...]:
    return (op.x,)


@row(ops.Ballot, "host.ballot", CPU, variants={"group"})
def _ballot(b: Builder, op: ops.Ballot, site: Site) -> tuple[Value, ...]:
    """The ballot of one lane is its own bit."""
    return (b.cast(flag(b, op.pred), op.results[0].type, CastKind.CONVERT),)


@row(ops.Vote, "host.vote", CPU, variants={"all.group", "any.group", "eq.group"})
def _vote(b: Builder, op: ops.Vote, site: Site) -> tuple[Value, ...]:
    return (flag(b, op.pred),)


@row(ops.Barrier, "host.warp_barrier", CPU, variants={"group"})
def _barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    return ()


def _one_thread(op: ops.Barrier, site: Site) -> bool:
    return site.threads == 1


@row(
    ops.Barrier,
    "host.lone_barrier",
    CPU,
    variants={"block"},
    guard=_one_thread,
    note="a block of one thread is always at its barrier, so the thread needs no frame to resume from",
)
def _lone_barrier(b: Builder, op: ops.Barrier, site: Site) -> tuple[Value, ...]:
    return ()


@row(ops.Math, "host.libm", CPU, variants={"exp", "log"}, guard=precise, note="the precise version only")
def _math(b: Builder, op: ops.Math, site: Site) -> tuple[Value, ...]:
    return (emit(b, HostLibm, op.results[0].type, op.fn.value, op.args),)


@row(ops.Intrinsic, "host.libm.libm", CPU, variants={"libm"})
def _libm(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A libm function by the host's C library: `<name>f`, or `<name>` for a double. A name the library lacks is refused
    when printed."""
    return (emit(b, HostLibm, op.results[0].type, op.name.removeprefix("libm."), op.args),)


@row(ops.Intrinsic, "host.fast", CPU, variants={"fast"})
def _fast(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...] | None:
    """A fast row on the CPU is its precise function: the root, the reciprocal and the quotient are planned arithmetic,
    and the others the C library's."""
    function = op.name.removeprefix("fast.")
    if function not in FAST_NAMES:
        return None
    result = op.results[0].type
    match function:
        case "sqrt":
            return (b.math(Fn.SQRT, *op.args),)
        case "recip":
            return (b.div(b.const(1.0, result), op.args[0]),)
        case "div":
            return (b.div(*op.args),)
        case _:
            return (emit(b, HostLibm, result, function, op.args),)
