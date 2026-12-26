"""Time nested layers of a warmed call on the same inputs.

Only the observed call pays for sys.monitoring. Separate batches measure
each layer through completion, including any overlapping device work.
"""

import inspect
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from functools import partial
from threading import get_ident
from types import CodeType, FrameType
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from .benchmark import BenchSample, steady

if TYPE_CHECKING:
    from ..enums import Match
    from ..ops.held import Absent, Returned, Split
    from ..runtime.api import Device, HostArgument
    from ..runtime.launcher import HeldLaunch

WARM = 160
_held: dict[CodeType, Enum] = {}
_replays: set[CodeType] = set()
_TOOL_IDS = (3, 4)

type Launches = tuple[tuple[HeldLaunch, tuple[HostArgument, ...]], ...]


def register_held(wrapper: CodeType, replay: CodeType, miss: Enum) -> None:
    """Observe library replay without importing the dispatch layer or wrapping hot calls."""
    _held.update({wrapper: miss, replay: miss})
    _replays.add(replay)


@value
class Rung:
    """One layer of a call: the call cut at that layer, timed as a steady series, and what the layer does.

    within: the rungs whose work this one runs inside it, so that its own cost is its time less theirs."""

    name: str
    does: str
    sample: BenchSample
    within: tuple[str, ...] = ()
    workspace_bytes: int = 0


@value
class Ladder:
    """Cumulative measurements from the public call down to the driver."""

    rungs: tuple[Rung, ...]

    @property
    def costs(self) -> Mapping[str, float]:
        """Differences between best batches. Overlap and noise can make these negative."""
        best = {rung.name: rung.sample.min_us for rung in self.rungs}
        return {rung.name: best[rung.name] - sum(best[each] for each in rung.within) for rung in self.rungs}

    def lines(self) -> list[str]:
        """Report cumulative batch timings. Device work can overlap host submission."""
        return [
            f"{rung.sample.median_us:8.2f} us  {rung.sample.phases()}  {rung.name}  {rung.does}" for rung in self.rungs
        ]


def ladder[T](fn: Callable[[], T], *, device: Device, calls: int, batches: int) -> Ladder | None:
    """Zero-arg `fn` split into the layers it crosses on `device`, each rung a steady series.

    None for a call that neither one held call nor one held launch answers: one that runs several kernels unheld, or
    a vendor library's own launches."""
    from ..runtime.launcher import launches

    time = partial(steady, calls=calls, batches=batches, sync=device.sync)
    for _ in range(WARM):
        before = launches()
        frames = _frames(fn)
        count = launches() - before
        if sum(frame.f_code in _replays for frame in frames) > 1:
            return None
        if (rungs := _answered(frames, count, time)) is not None:
            does = "the call as written, down to the work its recording repeats"
            return Ladder(rungs=(Rung(name="call", does=does, sample=time(fn), within=(rungs[0].name,)), *rungs))
    return None


def _answered(frames: Sequence[FrameType], count: int, time: partial[BenchSample]) -> tuple[Rung, ...] | None:
    """The rungs below a call that one held call replays, or that one held launch answers alone.

    None while a held function records or rests, or for a call of several launches unheld."""
    if len(frames) == 2 and frames[0].f_code in _replays and frames[1].f_code in _held:
        replay = frames[0].f_locals
        held, values, keys = replay["self"], replay["values"], replay.get("keys")
        if (split := held.split(values, keys)) is not None and len(split.launches) == count:
            repeat = partial(held.pair, values) if keys is None else partial(held, values, keys)
            return _replayed(repeat, split, time)
    if count != 1 or len(frames) != 1 or frames[0].f_code in _held:
        return None
    taken_args = frames[0].f_locals
    hot, args, launch, kwargs = (taken_args[name] for name in ("self", "args", "launch", "kwargs"))
    taken = Rung(
        name="take",
        does="the kernel's held launch: its arguments and context matched, the stream's admission and record",
        sample=time(partial(hot.take, args, launch, kwargs)),
        within=("pinned",),
    )
    return taken, *_pinned(((hot, hot.operands(args, kwargs)),), time)


def _driven(bare: Iterable[Callable[[], None]]) -> None:
    for each in bare:
        each()


def _claim_tool() -> int:
    """Reserve an unassigned ID without racing another tool's registration."""
    conflict: ValueError | None = None
    for tool in _TOOL_IDS:
        try:
            sys.monitoring.use_tool_id(tool, "krn.profile.ladder")
        except ValueError as error:
            conflict = error
        else:
            return tool
    raise RuntimeError("krn.profile.ladder needs a free sys.monitoring tool ID (3 or 4).") from conflict


def _frames[T](fn: Callable[[], T]) -> list[FrameType]:
    """Observe successful replays on this thread, excluding cache misses."""
    from ..runtime.launcher import Hot

    monitor, event = sys.monitoring, sys.monitoring.events.PY_RETURN
    frames: list[FrameType] = []
    owner = get_ident()
    misses = {**_held, Hot.take.__code__: None}

    def returned(code: CodeType, offset: int, result: Match | Returned | Absent) -> None:
        if get_ident() != owner or result is misses[code]:
            return
        if (own := inspect.currentframe()) and own.f_back:
            frames.append(own.f_back)

    tool = _claim_tool()
    try:
        monitor.register_callback(tool, event, returned)
        for code in misses:
            monitor.set_local_events(tool, code, event)
        fn()
    finally:
        monitor.free_tool_id(tool)
    return frames


def _pinned(launches: Launches, time: partial[BenchSample]) -> tuple[Rung, ...]:
    """The pinned launches' rung and, where each is one driver call, the driver's."""
    bare = [each for hot, _ in launches if (each := hot.pinned.bare) is not None]
    driver = (
        (Rung(name="driver", does="each driver call, its arguments packed", sample=time(partial(_driven, bare))),)
        if len(bare) == len(launches)
        else ()
    )
    pinned = Rung(
        name="pinned",
        does="each pinned launch: the stream's record of what it reads and writes",
        sample=time(partial(_queued_pinned, launches)),
        within=("driver",) if driver else (),
    )
    return pinned, *driver


def _queued_held(launches: Launches) -> None:
    for hot, operands in launches:
        hot.replay(operands)


def _queued_pinned(launches: Launches) -> None:
    for hot, operands in launches:
        hot.pinned(operands)


def _replayed(replay: Callable[[], Returned | Absent], split: Split, time: partial[BenchSample]) -> tuple[Rung, ...]:
    """The rungs of a held call, each the one below with one more of its steps, as the replay runs them.

    The match and the context check are timed alone, being checks that change nothing.

    The allocation's rung allocates for each call and queues on what it made, so the tensors a stream keeps until its
    marker are freed in place, as they are in the call."""
    tensors = split.allocate()
    scratch = split.workspace_bytes
    make = f"allocate output and reuse {scratch} bytes of private scratch" if scratch else "allocate and create views"
    return (
        Rung(
            name="replay",
            does="the held call's own frames and its result built",
            sample=time(replay),
            within=("match", "context", "allocate"),
        ),
        Rung(name="match", does="the call's views and values against the recording's", sample=time(split.match)),
        Rung(name="context", does="each launch's stream, device, settings and tables", sample=time(split.current)),
        Rung(name="make", does=make, sample=time(split.allocate), workspace_bytes=scratch),
        Rung(
            name="allocate",
            does=f"{make}, then queue the launches",
            sample=time(lambda: split.queue(split.allocate())),
            within=("queue",),
            workspace_bytes=scratch,
        ),
        Rung(
            name="queue",
            does="each launch's operands built from the call's tensors and checked against its own",
            sample=time(partial(split.queue, tensors)),
            within=("launch",),
        ),
        Rung(
            name="launch",
            does="each held launch: held to its tensors, admitted to its stream",
            sample=time(partial(_queued_held, split.launches)),
            within=("pinned",),
        ),
        *_pinned(split.launches, time),
    )
