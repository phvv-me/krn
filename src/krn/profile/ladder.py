"""A call split into the layers it crosses on its way to the driver, each timed as a steady series of its own.

A library call that a held call replays (`krn.lib.held`) crosses five layers: the call as written finds its recording,
the recording matches the call and builds the result, it allocates the call's tensors, then each held launch is admitted
to its stream, recorded by the stream, and queued by one driver call. A kernel's own call crosses the last three. Each
rung below the call runs the same work cut at one layer, on the call's own tensors and launches, so the time a rung
adds over the rungs it contains is that layer's cost a call, measured and not apportioned as a profiler's self times
are. The rungs are found by watching, for one call, the functions that answer a held function, a held call and a held
launch, with `sys.monitoring` events that start and stop around that call, so nothing outside a ladder pays for it.
"""

import inspect
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from types import CodeType, FrameType
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from .benchmark import BenchSample, steady
from .rung import Rung

if TYPE_CHECKING:
    from ..lib.held import Absent, Returned, Split
    from ..runtime.api import Device, HostArgument
    from ..runtime.launcher import HeldLaunch

# the calls a ladder waits for an answer: a General's contest can rest a held function 64 calls (`krn.lib.held`)
WARM = 160
# the functions that answer a held call and a held launch; this module names them, since `krn.runtime.launcher` imports
# `krn.profile`
HELD, HELD_CALL, HELD_LAUNCH = "Held.__call__", "HeldCall.__call__", "Hot.take"
_TOOL_IDS = 6  # sys.monitoring's tool ids

type Launches = tuple[tuple[HeldLaunch, tuple[HostArgument, ...]], ...]


@value
class Ladder:
    """A call from its own time down to its driver calls (`ladder`), each rung's own cost its time less the rungs it
    runs inside it; the costs add up to the call's time."""

    rungs: tuple[Rung, ...]

    @property
    def costs(self) -> Mapping[str, float]:
        """Each rung's own cost a call in microseconds: its best batch less those of the rungs within it."""
        best = {rung.name: rung.sample.min_us for rung in self.rungs}
        return {rung.name: best[rung.name] - sum(best[each] for each in rung.within) for rung in self.rungs}

    def lines(self) -> list[str]:
        """Each rung's time, its own cost, its share of the call and what it does."""
        total, costs = self.rungs[0].sample.min_us, self.costs
        return [
            f"{rung.sample.min_us:8.2f} us {costs[rung.name]:8.2f} us {costs[rung.name] / total:6.1%}  "
            f"{rung.name}: {rung.does}"
            for rung in self.rungs
        ]


def ladder[T](fn: Callable[[], T], *, device: Device, calls: int, batches: int) -> Ladder | None:
    """Zero-arg `fn` split into the layers it crosses on `device`, each rung a steady series.

    None for a call that neither one held call nor one held launch answers: one that runs several kernels unheld, or
    a vendor library's own launches."""
    time = partial(steady, calls=calls, batches=batches, sync=device.sync)
    for _ in range(WARM):
        if (rungs := _answered(_frames(fn), time)) is not None:
            does = "the call as written, down to the work its recording repeats"
            return Ladder(rungs=(Rung(name="call", does=does, sample=time(fn), within=(rungs[0].name,)), *rungs))
    return None


def _answered(frames: Sequence[FrameType], time: partial[BenchSample]) -> tuple[Rung, ...] | None:
    """The rungs below a call that one held call replays, or that one held launch answers alone.

    None while a held function records or rests, or for a call of several launches unheld."""
    for frame in (each for each in frames if each.f_code.co_qualname == HELD_CALL):
        held, values, keys = frame.f_locals["self"], frame.f_locals["values"], frame.f_locals["keys"]
        if (split := held.split(values, keys)) is not None:
            return _replayed(partial(held, values, keys), split, time)
    takes = [frame.f_locals for frame in frames if frame.f_code.co_qualname == HELD_LAUNCH]
    if len(takes) != 1 or any(frame.f_code.co_qualname == HELD for frame in frames):
        return None
    hot, args, launch, kwargs = (takes[0][name] for name in ("self", "args", "launch", "kwargs"))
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


def _frames[T](fn: Callable[[], T]) -> list[FrameType]:
    """The held functions, held calls and held launches one call of `fn` starts, in order."""
    monitoring, start = sys.monitoring, sys.monitoring.events.PY_START
    tool = next(each for each in range(_TOOL_IDS) if monitoring.get_tool(each) is None)
    frames: list[FrameType] = []

    def started(code: CodeType, offset: int) -> None:
        if code.co_qualname in {HELD, HELD_CALL, HELD_LAUNCH} and (own := inspect.currentframe()) and own.f_back:
            frames.append(own.f_back)

    monitoring.use_tool_id(tool, "krn.profile.ladder")
    monitoring.register_callback(tool, start, started)
    monitoring.set_events(tool, start)
    try:
        fn()
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, start, None)
        monitoring.free_tool_id(tool)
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
    return (
        Rung(
            name="replay",
            does="the held call's own frames and its result built",
            sample=time(replay),
            within=("match", "context", "allocate"),
        ),
        Rung(name="match", does="the call's views and values against the recording's", sample=time(split.match)),
        Rung(name="context", does="each launch's stream, device, settings and tables", sample=time(split.current)),
        Rung(
            name="allocate",
            does="the tensors the call allocates and views, and freed once their launches complete",
            sample=time(lambda: split.queue(split.allocate())),
            within=("queue",),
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
