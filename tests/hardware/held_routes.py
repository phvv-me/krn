"""Whether a held library function replays under each body of a `General` it calls, on one leaderboard cell.

A held function's first call times each body held by itself (`General._contest`), which stands for the later calls only
if the outer call replays with that body as the body replays alone. For each body of the `General`, kept for every
problem the cell met, this logs what each recording of the outer call read (held launches of those queued, spoiled or
not), whether its replays answer, and the steady time of a call; then the same for the body held by itself on the
operands the outer call gave it. Before those, the contest of the cell's first call logs each body's first run, which
sizes its timing batch, beside the time it then read and what the held calls of its runs did (recordings read,
replays answered or absent and why, and on NVIDIA the page-locked error buffers its launches leased and how many of
those leases allocated); `LINES=<n>` in the environment adds the `n` largest functions of those runs, and `PLAIN=1`
leaves the held calls and the leases uncounted, since a counter slows a replay by a microsecond and a contest's
reading can depend on how far the host runs ahead of the device. The time in the contest's waits is logged either way,
and `TIMED=<module:Class.method,...>` adds the time inside each of those functions during each body's timing, by 64
calls in order. Each contest also logs its garbage collections (generation and time) and the objects the collector
tracks, since one full collection inside a timed batch reads as the body's time.

argv: the `General` (`krn.lib.attention:attended`), the held function that calls it (`krn.lib.attention:attention`),
then profile_cell.py's arguments (version file, size class, type, device kind, calls a batch, problem). Run from a
tree's root with `PYTHONPATH=tests/bench/harness/src:src:.:tests/hardware`."""

import cProfile
import gc
import io
import logging
import os
import pstats
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from importlib import import_module

from krn.lib.held import Absent, Held, HeldCall, Recording, Returned
from profile_cell import Cell

from krn.frontend.kernel import Keyword
from krn.lib import general as contest
from krn.lib.general import General
from krn.profile import profile_call
from krn.runtime.api import Device
from krn.runtime.launcher import Hot

try:
    from krn._internals.cuda.core_stream import MappedPool
except ImportError:  # no CUDA bindings here: no launch leases a page-locked buffer
    lease = None
else:
    lease = MappedPool.lease

log = logging.getLogger("routes")
read, replayed, fastest = Recording.read, HeldCall.__call__, contest._fastest
counts: Counter[str] = Counter()
leased: list[float] = []
spent: dict[str, list[float]] = {}  # each function of `TIMED`: the seconds of each of its calls, in order
GROUP = 64  # the calls a logged sum of a timed function covers
collections: list[tuple[int, float]] = []  # each garbage collection of a contest: its generation and its seconds
collecting_since: list[float] = []
SLOW = 50e-6  # seconds past which a lease allocated: a pop of an idle buffer takes under a microsecond


def reading(recording: Recording, result: Returned, queued: int) -> bool:
    """`Recording.read`, logged."""
    held = sum(isinstance(told[0], Hot) for told in recording.told)
    unreplayable = sum(isinstance(told[0], Hot) and not told[0].replayable for told in recording.told)
    answer = read(recording, result, queued)
    log.info(
        "recording: %d held launches of %d queued (%d not replayable), spoiled %s, read %s",
        held,
        queued,
        unreplayable,
        recording.spoiled,
        answer,
    )
    return answer


def absence(call: HeldCall, values: Sequence[Keyword], keys: tuple[str, ...]) -> str:
    """Why a replay did not answer a call."""
    if call._placed(values, keys) is None:
        return "its views or values differ"
    if not all(hot.current() for hot in call._hots):
        return "a launch's context changed"
    return "a launch does not take its operands"


def replaying(call: HeldCall, values: Sequence[Keyword], keys: tuple[str, ...]) -> Returned | Absent:
    """`HeldCall.__call__`, with the reason logged when it does not answer."""
    answer = replayed(call, values, keys)
    if answer is Absent.ABSENT:
        log.info("replay absent: %s", absence(call, values, keys))
    return answer


def counting(recording: Recording, result: Returned, queued: int) -> bool:
    """`Recording.read`, counted."""
    answer = read(recording, result, queued)
    counts[f"recordings read {answer}"] += 1
    return answer


def answering(call: HeldCall, values: Sequence[Keyword], keys: tuple[str, ...]) -> Returned | Absent:
    """`HeldCall.__call__`, counted with the reason when it does not answer."""
    answer = replayed(call, values, keys)
    counts["replays answered" if answer is not Absent.ABSENT else f"replays absent, {absence(call, values, keys)}"] += 1
    return answer


def leasing(pool: MappedPool, nbytes: int) -> tuple[int, int]:
    """`MappedPool.lease`, timed: a lease past `SLOW` allocated page-locked memory."""
    start = time.perf_counter()
    buffer = lease(pool, nbytes)
    leased.append(time.perf_counter() - start)
    return buffer


def clocked(path: str) -> None:
    """Replace the function at `path` (`module:Class.method`) by one that adds each call's seconds to `spent`."""
    module, _, name = path.partition(":")
    *owners, attribute = name.split(".")
    owner = import_module(module)
    for each in owners:
        owner = getattr(owner, each)
    function, seconds = getattr(owner, attribute), spent.setdefault(path, [])

    def clocking[**P, R](*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            seconds.append(time.perf_counter() - start)

    setattr(owner, attribute, clocking)


def collecting(phase: str, info: dict[str, int]) -> None:
    """A `gc.callbacks` entry: each collection's generation and seconds go to `collections`."""
    if phase == "start":
        collecting_since.append(time.perf_counter())
    else:
        collections.append((info["generation"], time.perf_counter() - collecting_since.pop()))


def contested(run: Callable[[], Returned], wait: Callable[[], None], first: float) -> float:
    """`General`'s `_fastest`, with the first run, the time read and what the held calls of its runs did logged; with
    `LINES=<n>` in the environment the runs go under cProfile and their `n` largest functions are logged too."""
    counts.clear()
    leased.clear()
    collections.clear()
    for each in spent.values():
        each.clear()
    waits: list[float] = []

    def waited() -> None:
        start = time.perf_counter()
        wait()
        waits.append(time.perf_counter() - start)

    lines = int(os.environ.get("LINES", "0"))
    profiler = cProfile.Profile()
    if lines:
        profiler.enable()
    began = time.perf_counter()
    seconds = fastest(run, waited, first)
    total = time.perf_counter() - began
    profiler.disable()
    slow = [each for each in leased if each > SLOW]
    log.info(
        "contest: a first run of %.1f us, then %.1f us a call; %.1f ms in all, %.1f of them in %d waits (the "
        "largest %.1f); %s; %d page-locked buffers leased in %.1f ms, %d of them past 50 us in %.1f ms",
        first * 1e6,
        seconds * 1e6,
        total * 1e3,
        sum(waits) * 1e3,
        len(waits),
        max(waits, default=0.0) * 1e3,
        dict(counts),
        len(leased),
        sum(leased) * 1e3,
        len(slow),
        sum(slow) * 1e3,
    )
    log.info(
        "contest: %d garbage collections in %.1f ms, by generation and ms: %s; %d objects tracked, thresholds %s",
        len(collections),
        sum(seconds for _, seconds in collections) * 1e3,
        " ".join(f"{generation}:{seconds * 1e3:.1f}" for generation, seconds in collections),
        len(gc.get_objects()),
        gc.get_threshold(),
    )
    for path, each in spent.items():
        groups = [sum(each[at : at + GROUP]) * 1e3 for at in range(0, len(each), GROUP)]
        log.info(
            "contest: %.1f ms in %d calls of %s; by %d calls in order, ms: %s",
            sum(each) * 1e3,
            len(each),
            path,
            GROUP,
            " ".join(f"{group:.1f}" for group in groups),
        )
    if lines:
        text = io.StringIO()
        pstats.Stats(profiler, stream=text).sort_stats("tottime").print_stats(lines)
        log.info("%s", text.getvalue())
    return seconds


def named[**P, R](path: str) -> Callable[P, R]:
    module, _, name = path.partition(":")
    return getattr(import_module(module), name)


def watched(run: Callable[[], None], device: Device, held: Held, calls: int, label: str) -> None:
    """Six calls of `run` with every recording and refused replay of `held` logged, then its steady and device time."""
    held._calls, held._last, held._misses, held._rest = (), None, 0, 0
    Recording.read, HeldCall.__call__ = reading, replaying
    try:
        for _ in range(6):
            run()
        device.sync()
    finally:
        Recording.read, HeldCall.__call__ = read, replayed
    steady, *kernels = profile_call(run, device=device, label=label, calls=calls).lines(0)
    log.info("%s; %d replays held, %d calls of rest left", steady, len(held._calls), held._rest)
    log.info("\n".join(kernels))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    general_path, outer_path, version, size, kind, place, calls, *problem = sys.argv[1:]
    general: General = named(general_path)
    outer: Held = named(outer_path)
    given: list[tuple[tuple, dict]] = []
    called = General.__call__

    def keeping(self: General, *args: Keyword, **kwargs: Keyword) -> Returned:
        if self is general:
            given[:] = [(args, kwargs)]
        return called(self, *args, **kwargs)

    General.__call__, contest._fastest = keeping, contested
    gc.callbacks.append(collecting)
    for path in filter(None, os.environ.get("TIMED", "").split(",")):
        clocked(path)
    if not os.environ.get("PLAIN"):
        Recording.read, HeldCall.__call__ = counting, answering
        if lease is not None:
            MappedPool.lease = leasing
    cell = Cell(version, size, kind, place, *problem)
    Recording.read, HeldCall.__call__ = read, replayed
    bodies = [*(body for _, body in general.nodes), general.portable]
    for body in bodies:
        for site in list(general.chosen):
            general.chosen[site] = body
        watched(cell.call, cell.device, outer, int(calls), f"{outer_path} with {body.__name__} kept")
    args, kwargs = given[0]
    for body in bodies:
        alone = Held(body)
        watched(lambda alone=alone: alone(*args, **kwargs), cell.device, alone, int(calls), f"{body.__name__} held")


main()
