"""The pytest plugin that runs the benchmark examples. Each `_<language>.py` version file of an example folder is a test
module; its `@setup` functions are its tests, and the call a test hands to `bench` is timed once the test's body passed.
It registers under the `pytest11` entry point, so `pytest <examples> --bench-json <path>` (krn's examples are
`tests/bench`) runs it in any environment that has kbench, and it stays out of every other test.
"""

import ast
import fcntl
import gc
import importlib.util
import inspect
import logging
import os
import pkgutil
import re
import signal
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import partial
from itertools import product
from pathlib import Path
from types import FrameType, ModuleType
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from _pytest.outcomes import Failed

from . import languages, resume, scaling
from ._values import value
from .build import Build
from .callee import Callee, Rotation
from .capacity import bound_host_memory, host_memory_room
from .common import MEMORY_SHARE, SET, Common, is_version
from .constants import CACHE
from .data import Data, input_sets
from .foreign import Run
from .harness import Harness
from .host import FOREIGN, UNKNOWN_MACHINE, Host, Machine, bound_device_memory, default
from .light import Light, Peak, light, verdict
from .marker import BENCH
from .memory import Watch
from .placement import UNKNOWN, UNPLACED, Call, Placement, Probe, RanOn
from .precision import subbyte
from .profile import ProfileFields, artifact_path
from .protocol import Measurement, Protocol, Unfinishable
from .records import Recorder, Row, Session, exceeded, write_json
from .sources import version_source
from .sparsity import MODES
from .tokens import Tokens, measure, size_geomean

if TYPE_CHECKING:
    from pytest_timeout import Settings

log = logging.getLogger(__name__)
LOCK_PATH = Path("/tmp/kbench.lock")
MEASURING_OPTIONS = ("bench_json", "bench_resume", "bench_profile", "bench_session")
STUCK_SECONDS = 30.0
UNSUPPORTED = "unsupported"
STUCK_EXIT = 75
CUT_BOUNDS = frozenset({"first call", "body"})


class MachineLock:
    """The advisory lock that keeps a measuring benchmark session alone on its host.

    Overlapping sessions distort each other's timing and exhaust the host's memory, so a measuring session holds the
    lock alone (`fcntl.LOCK_EX`). A session that times nothing shares it with others like it (`fcntl.LOCK_SH`): two
    cards of one host are checked at once, and never during a measurement. It is held until `release`, and the kernel
    drops it with the descriptor even if the session dies."""

    def __init__(self, path: Path, report: Callable[[str], None], mode: int = fcntl.LOCK_EX) -> None:
        self._file = path.open("a")
        try:
            fcntl.flock(self._file, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            report(f"Waiting for another benchmark session on this host to release {path}")
            fcntl.flock(self._file, mode)

    def release(self) -> None:
        self._file.close()


class Overrun(Failed):
    """A benchmark phase outlived its bound. It is a `Failed`, which pytest reports as that phase's failure and whose
    teardown pytest catches, so the fixtures after it still tear down. No `except Exception` swallows it.

    reason: the row's error, the bound and what it bounded (`exceeded 3 s in the run`), then the projection that ended
    a series before the bound did (`Unfinishable`)."""

    def __init__(self, seconds: float, bound: str, projection: str | None = None) -> None:
        self.seconds = seconds
        self.reason = ", ".join(filter(None, (f"{exceeded(seconds)} in the {bound}", projection)))
        super().__init__(self.reason)


@contextmanager
def _bounded(item: pytest.Item, seconds: float, bound: str) -> Generator[None]:
    """Raise `Overrun` in the phase that runs once `seconds` pass, and disarm the alarm and restore the handler when the
    phase returns. The alarm is armed only while a phase runs, so pytest's bookkeeping between phases is never cut.

    A phase blocked in native code never sees the alarm, so a watchdog thread ends the process `STUCK_SECONDS` after
    it (`_Armed.abandon`), keeping the rows of the items before and a `timeout` row for this one. A bound nested in
    another (the first call's compile bound inside the body's) suspends the outer one, alarm and watchdog, while it
    runs, and the outer one resumes with the time it had left, so a compile never counts against the body. An overrun
    of a bound in `CUT_BOUNDS` marks the item `CUT`, so its session ends once its row is kept (`_end_if_cut`)."""

    def expire(signum: int, frame: FrameType | None) -> None:
        overrun = Overrun(seconds, bound)
        if bound in CUT_BOUNDS:
            item.stash[CUT] = overrun.reason
        raise overrun

    left, _ = signal.setitimer(signal.ITIMER_REAL, 0)
    if _ARMED:
        _ARMED[-1].watchdog.cancel()
    previous = signal.signal(signal.SIGALRM, expire)
    _ARMED.append(_Armed(item, Overrun(seconds, bound), seconds))
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        _disarm(previous, left)


class _Armed:
    """A bound in force: its item, the overrun it records, and the watchdog over its time."""

    @staticmethod
    def end_session(item: pytest.Item, message: str) -> None:
        """End the process with `STUCK_EXIT`, its rows kept, once the terminal has `message`.

        It goes out with pytest's capture suspended, as pytest-timeout does, since a log record or a captured line
        dies with the process."""
        log.error("%s", message)
        plugins = item.config.pluginmanager
        if (capture := plugins.get_plugin("capturemanager")) is not None:
            capture.suspend_global_capture(in_=True)
        if (terminal := plugins.get_plugin("terminalreporter")) is not None:
            terminal.write_line(message)
            terminal.flush()
        os._exit(STUCK_EXIT)

    def __init__(self, item: pytest.Item, overrun: Overrun, seconds: float) -> None:
        self.item = item
        self.overrun = overrun
        self.watchdog = threading.Timer(seconds + STUCK_SECONDS, self.abandon)
        self.watchdog.daemon = True
        self.watchdog.start()

    def abandon(self) -> None:
        """End the process whose phase of the item outlived its alarm in native code.

        The item is recorded as `timeout` and the rows are kept; the interpreter cannot unwind a thread waiting in
        native code, so the process exits at once."""
        failure = _row(self.item, "timeout", f"{self.overrun.reason}, stuck in native code")
        self.item.config.stash[RECORDER].add(_cleanup_failure(self.item, failure))
        _keep(self.item.config)
        message = f"{self.item.nodeid} stuck {STUCK_SECONDS:.0f} s past its timeout in native code; the session ends"
        self.end_session(self.item, message)


def _disarm(previous: signal.Handlers | Callable[[int, FrameType | None], object] | int | None, left: float) -> None:
    """End the innermost bound and resume the outer one.

    The alarm signal is held off throughout, so neither is left half done. An alarm that fired as the bound ended is
    taken here rather than delivered to the outer bound's handler; the outer bound gets its handler back, and its
    alarm and watchdog over the `left` seconds it had."""
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, 0)
    _ARMED.pop().watchdog.cancel()
    if signal.SIGALRM in signal.sigpending():
        signal.sigwait({signal.SIGALRM})
    signal.signal(signal.SIGALRM, previous)
    if _ARMED:
        outer = _ARMED[-1]
        _ARMED[-1] = _Armed(outer.item, outer.overrun, left)
        signal.setitimer(signal.ITIMER_REAL, max(left, 1e-6))
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})


def _end_if_cut(item: pytest.Item) -> None:
    """End the session after the row of an item whose call an overrun cut short (`CUT_BOUNDS`).

    The cut call may still run on the device and hold its memory, and every row after it would fail for that (L1_058
    and L1_097 on GH200, December 6). A resumed session runs the rest and retries the cut row last."""
    if (cut := item.stash.get(CUT, None)) is not None:
        _Armed.end_session(
            item, f"{item.nodeid}: {cut}, and the call it cut may still hold the device; the session ends"
        )


class Bench:
    """`bench(fn)` returns a proxy that runs `fn` and returns its result, and remembers the call so the plugin times it.
    A test's body runs once for each input set of its case, each set's body inside the benched call of the set before
    it (`Case.descend`), so a body waits at its call while the next set is placed. After the last set's first call the
    protocol times every set's call in turn; then each proxy calls once more, the check call, on the same arguments,
    and returns that output, so every body checks what its set's calls compute after the timed series, never the first
    call alone: a cache or work shared across calls fails there. A body times one call.

    `ran_on` and `vendor` are what the probe read from the framework right after the first set's first call, `prepared`
    whether that call runs a plan built before it (`kbench.languages.prepared`), and `first_call_ns` the host time of
    that call between two calls of `synchronize`. `derive` is the transform of a
    derived language (`kbench.derive`), applied to `fn` before it runs, None for a file's own. `compiling` bounds a
    first call, the one that compiles, by the protocol's `compile_seconds`. `bodies` counts the sets' bodies started,
    the first by pytest."""

    def __init__(
        self,
        probe: Probe,
        synchronize: Callable[[], None],
        derive: Callable[[Callable], Callable] | None,
        compiling: Callable[[], AbstractContextManager[None]],
        descend: Callable[[int], bool],
    ) -> None:
        self.probe = probe
        self.synchronize = synchronize
        self.derive = derive
        self.compiling = compiling
        self.descend = descend
        self.ran_on, self.vendor = RanOn.UNKNOWN, UNKNOWN
        self.prepared: bool | None = None
        self.calls: list[Callable[[], None]] = []
        self.bodies = 1
        self.first_call_ns: int | None = None

    def release(self) -> None:
        """Forget the calls the sets' bodies benched, and with them the arguments they hold, device memory included."""
        self.calls = []

    def __call__[**P, R](
        self, benched: Callable[P, R], *, check_scope: AbstractContextManager[None] | None = None
    ) -> Callable[P, R]:
        """Enter the optional scope only for the call whose result the oracle checks after timing."""
        fn = benched if self.derive is None else self.derive(benched)

        def proxy(*args: P.args, **kwargs: P.kwargs) -> R:
            if (index := len(self.calls)) == self.bodies:
                raise RuntimeError("a test times one call, and this test already benched one")
            if not index:
                self.prepared = languages.prepared((benched, args, kwargs))

            def run() -> None:
                fn(*args, **kwargs)

            self.calls.append(run)
            self.synchronize()
            start = time.perf_counter_ns()
            with self.compiling():
                output = fn(*args, **kwargs)
                self.synchronize()
            if not index:
                self.first_call_ns = time.perf_counter_ns() - start
                call = Call(fn=fn, output=output)
                self.ran_on, self.vendor = self.probe.ran_on(call), self.probe.vendor(call)
            if self.descend(index):
                with check_scope if check_scope is not None else nullcontext():
                    output = fn(*args, **kwargs)
                self.synchronize()
            return output

        return proxy


class Draws:
    """The input sets of one group of items, the one `pytest_collection_modifyitems` formed (a problem, size class and
    type, every language and device of it): set `index` is drawn on first use, and the next item of the group takes
    each drawn set, its findings cleared, while no version wrote into its inputs (`Data.reused`). So a family of 20
    languages draws a set and computes its float64 reference once."""

    def __init__(self, common: Common, size: str, kind: str | None, drawn: dict[int, Data] | None = None) -> None:
        self._common, self._size, self._kind = common, size, kind
        self._drawn = drawn or {}

    def __getitem__(self, index: int) -> Data:
        if index not in self._drawn:
            self._drawn[index] = Data(self._common, self._size, self._kind, index)
        return self._drawn[index]

    def reused(self) -> Draws:
        """These sets for the next item of the group, less any whose inputs a version wrote into, drawn again on use."""
        kept = {index: data for index, drawn in self._drawn.items() if (data := drawn.reused()) is not None}
        return Draws(self._common, self._size, self._kind, kept)


class Case:
    """One test run: the example's input sets at one size class, the host it runs on, the bench proxy whose calls the
    plugin times and probes, and for a version in another language, the runs its host opened, one a set. `count` is the
    sets the run takes (`kbench.data.input_sets`), `drawn` the sets whose bodies or runs started, `callees`,
    `measurement` and `harness` the timed series once it ran. `cold` says no earlier test of the session ran this
    version file in this language, so its first call compiles."""

    @staticmethod
    def _drawn(config: pytest.Config, common: Common, cell: Cell) -> Draws:
        """The input sets of `cell`, drawn by the items of its group as they need them (`Draws`).

        The last group's arrays go before a new draw, so a session holds one group's at a time, as it held one
        item's."""
        key = (common.folder, common.problem, common.seed, cell.size, cell.kind, cell.sparsity)
        held = config.stash.get(DRAWN, None)
        if held is None or held[0] != key:
            config.stash[DRAWN] = None
            held = key, Draws(common, cell.size, cell.kind)
        config.stash[DRAWN] = key, (draws := held[1].reused())
        return draws

    def __init__(self, *, item: pytest.Function, cell: Cell, host: Host, cold: bool) -> None:
        self.version = item.path
        self.cold = cold
        self.language = cell.language
        self._item = item
        derive = languages.get(self.language).derive
        protocol = item.config.stash[PROTOCOL]
        self.compiling = partial(_bounded, item, protocol.compile_seconds, "first call")
        self.bench = Bench(
            host.probe(self.language),
            host.synchronizer(self.language),
            None if derive is None else pkgutil.resolve_name(derive),
            self.compiling,
            self.descend,
        )
        common = _common(item)
        self.count = input_sets(common, common.at(cell.size), host.machine.memory_bytes)
        self.sets = self._drawn(item.config, common, cell)
        self.drawn: list[Data] = []
        self.data = self.take(0)
        self.host = host
        self.runs: list[Run] = []
        self.callees: tuple[Callee, ...] = ()
        self.measurement: Measurement | None = None
        self.calibration_batches: int | None = None
        self.harness: Harness | None = None

    @property
    def checked(self) -> bool:
        """Whether every set that ran checked its output."""
        return all(data.checked for data in self.drawn)

    @property
    def loose(self) -> bool:
        """Whether a set's checked output is outside the example's agreement bound."""
        return any(data.loose for data in self.drawn)

    @property
    def max_error(self) -> float | None:
        return max((data.last_error for data in self.drawn if data.last_error is not None), default=None)

    @property
    def max_ulp(self) -> float | None:
        return max((data.last_ulp for data in self.drawn if data.last_ulp is not None), default=None)

    def take(self, index: int) -> Data:
        """Set `index`, kept among the sets this run ran."""
        while len(self.drawn) <= index:
            self.drawn.append(self.sets[len(self.drawn)])
        return self.drawn[index]

    def timable(self) -> bool:
        """Whether the first set's call may be timed: no output empty by declaration, no call run where its
        language does not run here, which `_measured` records untimed, and no `--bench-disable`."""
        checked_only = self._item.config.getoption("bench_disable")
        return not checked_only and not self.data.empty_work and _misplaced(self._item, self) is None

    def descend(self, index: int) -> bool:
        """Go on after the first call of set `index`: run the next set's body, with that set as its `data` and its other
        fixtures as pytest made them, or after the last set's time every set's call. Whether the calls were timed, so
        each body checks a check call's output."""
        if not index and not self.timable():
            return False
        if index + 1 < self.count:
            self.bench.bodies += 1
            item, data = self._item, self.take(index + 1)
            names = inspect.signature(item.obj).parameters
            item.obj(**{name: data if name == "data" else item.funcargs[name] for name in names})
        else:
            self.time([self.host.callee(self.language, call) for call in self.bench.calls])
        return self.measurement is not None

    def time[Out](self, callees: Sequence[Callee[Out]]) -> None:
        """Time `callees`, one a set, in turn (`Rotation`) under the protocol, bounded by its `run_seconds` or by its
        projection past them (`Unfinishable`). The device memory watch stops first: its thread reads the device every
        millisecond, which no timed series may run beside."""
        item = self._item
        if (watch := item.stash.get(WATCH, None)) is not None:
            watch.stop()
        protocol = item.config.stash[PROTOCOL]
        machine = self.host.machine
        placement = _placed(self, machine).ran_on
        rotation = Rotation(callees, self.host.guard if placement == RanOn.GPU else None)
        self.callees = rotation.callees
        allocation = machine.cpu_allocation if placement == RanOn.CPU else None
        self.harness = Harness.of(protocol, rotation, cpu_allocation=allocation)
        try:
            with _bounded(item, protocol.run_seconds, "run"):
                self.measurement = protocol.measure(rotation)
                if self.measurement.steady is not None:
                    self.calibration_batches = rotation.batch_turns - self.measurement.steady.n
        except Unfinishable as projected:
            raise Overrun(protocol.run_seconds, "run", projected.reason) from projected

    def release(self) -> None:
        """Forget the calls the bench remembers and the callees that timed them, and close the runs this case opened
        with the device memory they hold."""
        self.bench.release()
        self.callees = ()
        for run in self.runs:
            run.close()
        self.runs = []


@value
class Place[D]:
    """A device a session's conftest lists under DEVICES: its position there, its label and the device.

    revision, build: what a cell of a language runs on there, as a digest that a resumed session matches and as the
    fields its row keeps."""

    index: int
    label: str
    device: D
    host: Host | None = None
    revision: Callable[[str], str | None] | None = None
    build: Callable[[str], Build] | None = None


@value
class Cell[D]:
    """What one benchmark item runs: a language (the file's own or one derived from it), a size class, the number type
    it runs at beside its inputs' own, and the device it takes, None for a version that places itself."""

    language: str
    size: str
    kind: str | None = None
    place: Place[D] | None = None
    problem: str | None = None
    sparsity: str = "dense"

    def label(self, own: str) -> str:
        """The item's id: its problem in a family, then its size class, type and device, after the language where it
        is not the file's `own`."""
        language = None if self.language == own else self.language
        place = self.place.label if self.place is not None else None
        return "-".join(
            filter(
                None,
                (
                    self.problem,
                    language,
                    self.size,
                    self.kind,
                    place,
                    self.sparsity if self.sparsity != "dense" else None,
                ),
            )
        )


RECORDER = pytest.StashKey[Recorder]()
DRAWN = pytest.StashKey[tuple[tuple[Path, str | None, int, str, str | None, str], Draws] | None]()
RESUME_KEY = pytest.StashKey[str]()
RESUMED = pytest.StashKey[int]()
NAMED_SEED = pytest.StashKey[int | None]()
MATCHED_CASE = pytest.StashKey[bool]()
CHECKPOINT = pytest.StashKey[resume.Checkpoint]()
RESULT = pytest.StashKey[Path]()
DEVICES = pytest.StashKey[tuple[Place | tuple[str, object], ...]]()
CASE = pytest.StashKey[Case]()
RAN = pytest.StashKey[set[tuple[Path, str, int | None]]]()
COLLECTED_SOURCE = pytest.StashKey[dict[Path, tuple[str, str, Tokens]]]()
ORACLE_STATUS = pytest.StashKey[str]()
LOCK = pytest.StashKey[MachineLock]()
MACHINE = pytest.StashKey[Machine]()
TIMEOUT = pytest.StashKey[float]()
CUT = pytest.StashKey[str]()
_ARMED: list[_Armed] = []
PROTOCOL = pytest.StashKey[Protocol]()
PEAKS = pytest.StashKey[dict[Host, Peak | None]]()
ROW = pytest.StashKey[Row]()
WATCH = pytest.StashKey[Watch]()


class CapacityLimit(pytest.skip.Exception):
    """A benchmark could not fit within the run's memory budget."""


class NamedRefusal(pytest.skip.Exception):
    """Raised by a version after it asserts a refusal by name: krn refused the kernel with a named error, or the device
    cannot hold the example's warp. Its row is `unsupported` with the refusal as the reason, never a pass."""

    @staticmethod
    @contextmanager
    def on(error: type[Exception], *, phrase: str, reason: str) -> Generator[None]:
        """Refuse by name where the version's own toolchain refuses the device.

        An `error` whose text holds `phrase` becomes the refusal `reason`; any other error passes through."""
        try:
            yield
        except error as raised:
            if phrase not in str(raised):
                raise
            raise NamedRefusal(f"unsupported: {reason}") from raised

    @staticmethod
    def triton_fp8(error: type[Exception]) -> AbstractContextManager[None]:
        """Refuse float8_e4m3fn below sm_89, where Triton has no fp8e4nv type, alone or under Helion."""
        return NamedRefusal.on(error, phrase="fp8e4nv not supported", reason="Triton has no float8_e4m3fn below sm_89")


class Version(pytest.Module):
    """A version file. Its `@setup` functions are its tests. A language that its common.toml lists as unsupported, or
    whose imports this environment lacks, is never imported: each size class it would run is an item that skips with
    the reason. An import that a `try` guards and this environment lacks too refuses the file the same way, once
    pytest reports it."""

    def collect(self) -> Iterator[pytest.Item | pytest.Collector]:
        if (reason := self._unsupported()) is not None:
            yield from _refused(self, reason)
            return
        try:
            yield from super().collect()
        except pytest.Collector.CollectError as error:
            if not isinstance(cause := error.__cause__, ImportError):
                raise
            yield from _refused(self, f"{cause.name or cause} is not installed in this environment")
        except RuntimeError as error:
            cause = error.__cause__
            if not isinstance(cause, OSError) or not str(error).startswith("Failed to load the shared library "):
                raise
            yield from _refused(self, f"{error}: {cause}")

    def _unsupported(self) -> str | None:
        common = Common.load(self.path.parent)
        language = languages.language_of(self.path)
        if language in common.unsupported:
            return common.unsupported[language]
        if (missing := _missing_import(self.path)) is not None:
            return f"{missing} is not installed in this environment"
        return None


class Foreign(pytest.Module):
    """A version file in a language other than Python, which no Python module holds. Its host's run is one item per
    size class of the example's default sizes, as a Python version's test is. A language its common.toml lists as
    unsupported, or whose host reports missing here, is refused the same way."""

    def collect(self) -> Iterator[pytest.Item]:
        language = languages.language_of(self.path)
        common = Common.load(self.path.parent)
        if (reason := common.unsupported.get(language) or FOREIGN[self.path.suffix].missing()) is not None:
            yield from _refused(self, reason)
            return
        yield from _stubs(self, language, _foreign)


def _refused(collector: pytest.Module, reason: str) -> list[pytest.Function]:
    """One item per default size class of the example, each of which skips with `reason`."""

    def refused(cell: Cell, machine: Machine) -> None:
        pytest.skip(reason)

    return _stubs(collector, UNSUPPORTED, refused)


def _stubs(collector: pytest.Module, name: str, function: Callable[..., None]) -> list[pytest.Function]:
    """The items of a version file that is not imported: `function` under `name`, once per cell."""
    module = ModuleType(collector.nodeid)
    module.__file__ = str(collector.path)
    setattr(module, name, function)
    collector.obj = module
    return _items(collector, name, function)


def _items(collector: pytest.Module, name: str, function: Callable[..., None]) -> list[pytest.Function]:
    """The items pytest generates for `function`, one per cell `pytest_generate_tests` gives it, and none when the
    session leaves it no size class to run."""
    return [item for item in collector._genfunctions(name, function) if cell_of(item) is not None]


def _foreign(case: Case) -> None:
    """The test of a version in another language: its host opens a run for each input set and makes its first call,
    the plugin times the runs' callees in turn, and then each run's outputs, its last call's, are checked."""
    run = FOREIGN[case.version.suffix]
    with case.compiling():
        run.build(case.version)

    def opened(index: int) -> None:
        case.runs.append(each := run.open(case.version, case.take(index), case.host))
        with case.compiling():
            each.execute()

    opened(0)
    if case.timable():
        for index in range(1, case.count):
            opened(index)
        case.time([each.callee for each in case.runs])
    for each, data in zip(case.runs, case.drawn, strict=True):
        each.verify(data)


NATIVE_PRECISION = pytest.StashKey[bool]()
PRECISION_ERROR = pytest.StashKey[str]()
MARK_NAMES = pytest.StashKey[set[str]]()
LEADERBOARD_FORMATS = pytest.StashKey[tuple[str, ...]]()
LEADERBOARD_SIZES = pytest.StashKey[tuple[int, ...]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--bench-sparsity", choices=(*MODES, "all", "dense"), help="Compressed storage on declared operands"
    )
    parser.addoption("--bench-operation", help="collect cases belonging to this leaderboard operation")
    parser.addoption("--bench-problem", help="collect the named manifest problem")
    parser.addoption(
        "--leaderboard", action="store_true", help="use the formats and sizes configured for the leaderboard"
    )
    parser.addoption(
        "--bench-json",
        metavar="PATH",
        help="write one row per benchmark run to this JSON file, or to a directory that gets a file of each run",
    )
    parser.addoption(
        "--bench-profile",
        action="store_true",
        help="run each timed call once more in a native activity window after its timing, and attach its kernels, "
        "device and wall time and bound to its row; with --bench-json, save each full profile beside the result file",
    )
    parser.addoption(
        "--bench-languages",
        metavar="LANG,...",
        help="run only the versions of these languages, comma-separated with no spaces; each unsupported or "
        "unimportable one still gets its own refused row",
    )
    parser.addoption(
        "--bench-places",
        metavar="PLACE,...",
        help="run only the items of the devices with these labels in the conftest's DEVICES, comma-separated",
    )
    parser.addoption(
        "--bench-ladder",
        action="store_true",
        help="run the scaling ladder in place of small and the timed size: up to seven sizes along the batch axis of "
        "each example, from one row to the timed size, each a row of its own, and one scaling row per version and "
        "device with its floor, asymptotic rate and half-rate work; an example with no batch axis has no item",
    )
    parser.addoption(
        "--bench-grid",
        action="store_true",
        help="run the scaling grid in place of small and the timed size: every combination of the extents the "
        "example's [grid] table gives its axes, over the sizes of kb, that fits the device memory; each cell a row of "
        "its own, sized grid:<axis>=<extent>,...; an example with no [grid] table has no item",
    )
    parser.addoption(
        "--bench-session",
        type=Session.parse,
        metavar="CAMPAIGN:ENVIRONMENT:REPLICATE:ORDER",
        help="the campaign and environment names followed by integer replicate and order, recorded with every row",
    )
    parser.addoption(
        "--bench-resume",
        action="store_true",
        help="reuse verified cells, of every language, in the leaderboard output directory for the same target, code "
        "and replicate",
    )
    parser.addoption("--bench-no-lock", action="store_true", help="skip the machine lock, for tests")
    parser.addoption(
        "--bench-disable",
        action="store_true",
        help="check each version's first call against its oracle and stop: no timing series and no rows, a quick "
        "check of the versions and not a measurement",
    )
    parser.addoption(
        "--bench-run-seconds",
        type=float,
        help="bound the complete timing protocol on this machine, including its cache flushes and warmup",
    )
    parser.addoption(
        "--bench-compile-seconds",
        type=float,
        help="the bound on a version's body, its compile included, in place of the protocol's; a campaign's unrecorded "
        "first round lifts it so the caches fill once",
    )
    parser.addoption(
        "--bench-size",
        metavar="CLASS,...",
        help="run decades (side lengths 1 through 1,000,000) or comma-separated size classes",
    )
    parser.addoption(
        "--bench-set",
        metavar="AXIS=EXTENT,...",
        help="override dimensions of the largest size class. A family runs the problems that have every named axis",
    )
    parser.addoption(
        "--bench-seed",
        type=int,
        help="draw the input sets and the rows a check samples from this seed; without it a --bench-session takes its "
        "campaign replicate's and any other session draws its own, so neither is known from common.toml. Every row "
        "records it",
    )


def _refuse_measuring_options(config: pytest.Config) -> None:
    """Refuse `--bench-disable` beside an option that only a measurement reads, naming that option."""
    flags = ", ".join(f"--{name.replace('_', '-')}" for name in MEASURING_OPTIONS if config.getoption(name))
    if flags and config.getoption("bench_disable"):
        raise pytest.UsageError(f"--bench-disable times nothing and writes no rows, so it takes no {flags}")


def pytest_configure(config: pytest.Config) -> None:
    _refuse_measuring_options(config)
    if config.getoption("leaderboard"):
        if any(config.getoption(name) for name in ("bench_grid", "bench_ladder", "bench_set", "bench_size")):
            raise pytest.UsageError("--leaderboard selects its own size sweep")
        if config.getoption("bench_languages") is None:
            config.option.bench_languages = "krn"
    named = config.stash[NAMED_SEED] = config.getoption("bench_seed")
    if named is None:
        campaign = config.getoption("bench_session")
        config.option.bench_seed = int.from_bytes(os.urandom(4)) if campaign is None else campaign.seed
    config.option.continue_on_collection_errors = True
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE / "inductor"))
    config.addinivalue_line("markers", f"{BENCH}: the test of a benchmark version file, which `@setup` marks")
    config.stash[RECORDER] = Recorder()
    protocol = Protocol()
    compile_seconds = config.getoption("bench_compile_seconds")
    run_seconds = config.getoption("bench_run_seconds")
    config.stash[PROTOCOL] = replace(
        protocol,
        compile_seconds=protocol.compile_seconds if compile_seconds is None else compile_seconds,
        run_seconds=protocol.run_seconds if run_seconds is None else run_seconds,
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the items of the languages `--bench-languages` names, deselecting the rest by name, then run the items of
    one problem, size class and type together, every language and device of it in a row, so they share its data
    (`Case._drawn`); the groups keep the order they first appear in."""
    if (chosen := config.getoption("bench_languages")) is not None:
        wanted = set(chosen.split(","))
        kept = [item for item in items if (cell := cell_of(item)) is None or cell.language in wanted]
        config.hook.pytest_deselected(items=[item for item in items if item not in kept])
        items[:] = kept
    groups: dict[tuple[Path, str | None, str, str | None, str] | pytest.Item, list[pytest.Item]] = {}
    for item in items:
        cell = cell_of(item)
        groups.setdefault(
            item if cell is None else (item.path.parent, cell.problem, cell.size, cell.kind, cell.sparsity), []
        ).append(item)
    items[:] = [item for group in groups.values() for item in group]


def pytest_collection_finish(session: pytest.Session) -> None:
    """Hold the machine lock from collection on, once a benchmark item exists, so that another benchmark session on this
    host waits for it. A session of other tests takes no lock."""
    config = session.config
    if config.stash.get(MATCHED_CASE, True) is False and not session.testsfailed:
        filters = [
            f"--{name.replace('_', '-')}={value}"
            for name in ("bench_problem", "bench_operation", "bench_set", "bench_size")
            if (value := config.getoption(name))
        ]
        raise pytest.UsageError(f"no leaderboard case matches {' '.join(filters)}")
    restart = config.getoption("bench_resume")
    destination = config.getoption("bench_json")
    if restart and not destination:
        raise pytest.UsageError("--bench-resume needs a receipt destination (--bench-json)")
    sources = {}
    if destination and not config.getoption("bench_profile") and (restart or not config.option.collectonly):
        sources = _pin_resume_keys(session)
        if (root := os.environ.get("MB_CHECKPOINT")) and any(RESUME_KEY in item.stash for item in session.items):
            config.stash[CHECKPOINT] = resume.Checkpoint(Path(root), resume.output_folder(destination))
    if (
        not config.option.collectonly
        and not config.getoption("bench_no_lock")
        and LOCK not in config.stash
        and any(cell_of(item) is not None for item in session.items)
    ):
        terminal = session.config.pluginmanager.get_plugin("terminalreporter")

        def report(message: str) -> None:
            if terminal is None:
                log.info(message)
            else:
                terminal.write_line(message)
                terminal.flush()

        mode = fcntl.LOCK_SH if config.getoption("bench_disable") else fcntl.LOCK_EX
        config.stash[LOCK] = MachineLock(LOCK_PATH, report, mode)
    if restart and sources:
        _resume_items(session, sources)
    if not config.option.collectonly:
        config.stash[PEAKS] = _peaks(session)


def _peaks(session: pytest.Session) -> dict[Host, Peak | None]:
    """The speed of light of each host the session's items time on, read once here, before the first timed series,
    since a host that measures it runs kernels whose heat must not fall inside one."""
    hosts = {_host(cell.place) for item in session.items if (cell := cell_of(item)) is not None}
    return {host: host.peak for host in hosts}


def _pin_resume_keys(session: pytest.Session) -> dict[Path, tuple[str, str]]:
    """Bind each cell of a placed version, in any language, to the runtime loaded before the machine lock: its version
    source, the environment's installed packages (`revision`) and the device. A board on a queue of short jobs (the
    GH200's 30 minutes) continues every language's folder this way, not krn's alone. The seed is not bound: it is
    the campaign replicate's in every pass of a board, and a kept row records the one it was measured on; under a
    named `--bench-seed` only a row drawn with it is kept (`resume.history`)."""
    config = session.config
    sources = {path: (entry, workload) for path, (entry, workload, _) in config.stash.get(COLLECTED_SOURCE, {}).items()}
    inventory = tuple(
        (p.label, p.host.machine.gpu) for p in config.stash.get(DEVICES, ()) if isinstance(p, Place) and p.host
    )
    settings = (asdict(config.stash[PROTOCOL]), str(config.getoption("bench_session")), inventory)
    for item in session.items:
        cell = cell_of(item)
        if cell is None or cell.place is None or PRECISION_ERROR in item.stash:
            continue
        place = cell.place
        if place.host is None or place.revision is None or (revision := place.revision(cell.language)) is None:
            continue
        if item.path not in sources:
            sources[item.path] = version_source(item.path)
        machine = place.host.machine
        item.stash[RESUME_KEY] = resume.digest(
            sources[item.path],
            item.path.parent.name,
            item.path.name,
            item.name,
            cell.sparsity,
            settings,
            revision,
            place.label,
            machine.name,
            machine.vendor,
            machine.cpu,
            machine.gpu,
            machine.index,
            asdict(machine.cpu_allocation) if machine.kind == RanOn.CPU and machine.cpu_allocation else None,
        )
    return sources


def _resume_items(session: pytest.Session, sources: dict[Path, tuple[str, str]]) -> None:
    config = session.config
    folder = resume.output_folder(config.getoption("bench_json"))
    try:
        checkpoint = config.stash.get(CHECKPOINT, None)
        if checkpoint and not config.option.collectonly:
            checkpoint.restore(folder)
        attempts = resume.history(
            folder,
            archived=checkpoint.files() if checkpoint and config.option.collectonly else (),
            seed=config.stash[NAMED_SEED],
        ).cells
    except (ValueError, OSError) as error:
        raise pytest.UsageError(f"could not read leaderboard receipts in {folder}: {error}") from error
    current = {}
    resumed = []
    unseen = []
    retries = []
    for item in session.items:
        key = item.stash.get(RESUME_KEY, None)
        if key is None or key not in attempts:
            unseen.append(item)
            continue
        stamp, verified = attempts[key]
        if verified:
            if item.path not in current:
                current[item.path] = version_source(item.path)
            if sources[item.path] == current[item.path]:
                resumed.append(item)
                continue
        retries.append((stamp, item))
    session.items[:] = [*unseen, *(item for _, item in sorted(retries, key=lambda pair: pair[0]))]
    if resumed:
        config.stash[RESUMED] = len(resumed)
        config.hook.pytest_deselected(items=resumed)
        if (terminal := config.pluginmanager.get_plugin("terminalreporter")) is not None:
            terminal.write_line(f"Resumed {len(resumed)} verified leaderboard cells from {folder}")


def pytest_collectstart(collector: pytest.Collector) -> None:
    """Pin the code and its size before importing a version or waiting for the machine lock."""
    if isinstance(collector, Version | Foreign) and not collector.config.option.collectonly:
        sources = collector.config.stash.setdefault(COLLECTED_SOURCE, {})
        if collector.path not in sources:
            sources[collector.path] = (*version_source(collector.path), measure(collector.path))


@pytest.hookimpl(wrapper=True)
def pytest_collect_file(
    file_path: Path, parent: pytest.Collector
) -> Generator[None, list[pytest.Collector], list[pytest.Collector]]:
    """Use the benchmark collector once per version, even when pytest selects a Python file by path."""
    collectors = yield
    if not is_version(file_path):
        return collectors
    own = languages.language_of(file_path)
    languages.get(own)
    chosen = parent.config.getoption("bench_languages")
    if chosen is not None and set(chosen.split(",")).isdisjoint((own, *languages.derived(file_path))):
        return []
    if file_path.suffix in FOREIGN:
        return [Foreign.from_parent(parent, path=file_path)]
    return [Version.from_parent(parent, path=file_path)]


def pytest_pycollect_makeitem(
    collector: pytest.Collector, name: str, obj: Callable[..., None]
) -> list[pytest.Function] | None:
    """A `@setup` function of a version file is a test, whatever its name."""
    if not isinstance(collector, Version) or all(found.name != BENCH for found in getattr(obj, "pytestmark", ())):
        return None
    return _items(collector, name, obj)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One item a cell, as the parameter `cell`, marked by its language, size class, type and topics.

    A `@setup` function runs each size class of the session in its file's language and in every language derived from
    it, once more at each number type of an example it is written for, and on each device the session's conftest lists
    when it takes a `device`. A version that is not imported runs each size class in its own language."""
    collector = metafunc.definition.getparent(pytest.Module)
    if not isinstance(collector, Version | Foreign):
        return
    config = metafunc.config
    folder = collector.path.parent
    own = languages.language_of(collector.path)
    timed = metafunc.definition.get_closest_marker(BENCH) is not None
    explicit_device = timed and "device" in metafunc.fixturenames
    refused_krn = config.getoption("leaderboard") and not timed and own == "krn"
    places = _places(config) if explicit_device or refused_krn else _implicit_places(config, own)
    marked = []
    cases = Common.matching(
        folder,
        name=config.getoption("bench_problem"),
        operation=config.getoption("bench_operation"),
        dimensions=config.getoption("bench_set"),
        presets=config.getoption("bench_size"),
    )
    config.stash[MATCHED_CASE] = config.stash.get(MATCHED_CASE, False) or bool(cases)
    requested = config.getoption("bench_sparsity")
    selected = requested or ("dense" if config.getoption("bench_ladder") else "all")
    if selected != "dense" and config.getoption("bench_ladder"):
        raise pytest.UsageError("Use a separate dense scaling ladder")
    for common in cases:
        if common.sparse_input:
            if selected == "dense":
                continue
            modes = MODES if selected == "all" else (selected,)
        elif requested in (None, "dense"):
            modes = ("dense",)
        else:
            continue
        problem = common.problem
        if own in common.unsupported and not config.getoption("leaderboard"):
            continue
        native = next(iter(common.inputs.values())).dtype
        runs = [own, *(name for name in languages.derived(collector.path) if timed and name not in common.unsupported)]
        for language in runs:
            absent = () if (reason := languages.get(language).missing()) is None else (pytest.mark.skip(reason=reason),)
            kinds = [None, *common.types_for(language)]
            if config.getoption("leaderboard"):
                kinds = (
                    [None]
                    if common.native_only
                    else [None if name == native else name for name in config.stash[LEADERBOARD_FORMATS]]
                )
            for place in places:
                for size, kind, mode in product(_default_sizes(common, config, place), kinds, modes):
                    cell = Cell(language=language, size=size, kind=kind, place=place, problem=problem, sparsity=mode)
                    words = (
                        cell.language,
                        cell.size,
                        mode,
                        kind or "native",
                        kind or native,
                        *common.topics,
                        *filter(None, [problem]),
                    )
                    if common.operation:
                        words = (*words, common.operation.lower())
                    if config.getoption("leaderboard") and common.decade_axes:
                        words = (*words, f"size_{common.at(size)[common.decade_axes[0]]}")
                    if config.getoption("leaderboard") and common.fixed_size:
                        words = (*words, "fixed_size")
                    marked.append(
                        pytest.param(
                            cell,
                            id=cell.label(own),
                            marks=[*absent, *(mark(config, word) for word in dict.fromkeys(words))],
                        )
                    )
    metafunc.parametrize("cell", marked, indirect=True)


def _places(config: pytest.Config) -> list[Place | None]:
    """The devices the session's conftest lists under DEVICES, narrowed to the labels `--bench-places` names; one
    empty place where it lists none."""
    devices = config.stash.get(DEVICES, ())
    places = [
        entry if isinstance(entry, Place) else Place(index=index, label=entry[0], device=entry[1])
        for index, entry in enumerate(devices)
    ]
    if named := config.getoption("--bench-places"):
        wanted = set(named.split(","))
        if missing := wanted.difference(place.label for place in places):
            labels = ", ".join(place.label for place in places)
            raise pytest.UsageError(f"unknown --bench-places {', '.join(sorted(missing))}; available devices: {labels}")
        places = [place for place in places if place.label in wanted]
    return [*places] if places else [None]


def _host(place: Place | None) -> Host:
    return place.host if place is not None and place.host is not None else default()


def _implicit_places(config: pytest.Config, language: str) -> list[Place | None]:
    """The selected places a version that chooses its own device can actually use.

    A CPU language runs on the default host when the session lists no CPU place, as on a GPU machine whose places are
    its GPUs alone (board 8 lost every Numba row on the GH200 to an empty list, 2026-12-02)."""
    if languages.get(language).clock is languages.Clock.CPU and config.stash.get(DEVICES, ()):
        return [place for place in _places(config) if _host(place).machine.kind == RanOn.CPU][:1] or [None]
    if not config.getoption("bench_places"):
        return [None]
    selected = _places(config)
    return [place for place in selected if _host(place).machine.same_placement(default().machine)][:1]


def cell_of(item: pytest.Item) -> Cell | None:
    """The cell of a benchmark item, None for any other test."""
    spec = getattr(item, "callspec", None)
    found = None if spec is None else spec.params.get("cell")
    return found if isinstance(found, Cell) else None


def _cell(item: pytest.Item) -> Cell:
    """The cell of an item that is a benchmark's."""
    if (cell := cell_of(item)) is None:
        raise LookupError(f"{item.nodeid} is no benchmark item")
    return cell


def mark_precision(item: pytest.Item, cell: Cell, hardware_native: Callable[[str, str], bool]) -> None:
    """Compute the precision decision at collection so selection and setup use the same result."""
    common = _common(item)
    dtype = cell.kind or next(iter(common.inputs.values())).dtype
    if subbyte(dtype):
        arch = _host(cell.place).machine.arch
        if not hardware_native(dtype, arch):
            item.stash[PRECISION_ERROR] = f"{arch} has no verified native {dtype} hardware support"
        elif dtype not in common.native_kernels.get(cell.language, {}).get(arch, ()):
            item.stash[PRECISION_ERROR] = f"{common.name} has no native {dtype} {cell.language} kernel for {arch}"
        item.stash[NATIVE_PRECISION] = PRECISION_ERROR not in item.stash
    if PRECISION_ERROR not in item.stash:
        item.add_marker(mark(item.config, "native_dtype"))


def mark(config: pytest.Config, word: str) -> pytest.MarkDecorator:
    """The mark named `word`, registered on first use, so `-m "krn and softmax and mid"` selects by language, topic,
    size and type."""
    name = re.sub(r"\W", "_", word)
    registered = config.stash.setdefault(MARK_NAMES, set())
    if name not in registered:
        config.addinivalue_line("markers", f"{name}: a benchmark item's language, size, type, topic or device")
        registered.add(name)
    return getattr(pytest.mark, name)


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    """Record one row after teardown, retaining both the first failure and any cleanup error."""
    if cell_of(item) is None or (call.when == "setup" and call.excinfo is None):
        return
    if call.when != "teardown":
        item.stash[ROW] = _verdict(item, call)
    else:
        row = item.stash.get(ROW, None)
        if call.excinfo is not None:
            row = _cleanup_failure(item, _verdict(item, call))
        if row is not None:
            item.config.stash[RECORDER].add(row)
            _keep(item.config)
        _end_if_cut(item)


@pytest.hookimpl(optionalhook=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> bool | None:
    """Bound each phase of a benchmark item by the timeout, in place of pytest-timeout's alarm, which would cover the
    whole item and fire wherever the item stands. Any other item keeps pytest-timeout's alarm."""
    if cell_of(item) is None:
        return None
    item.stash[TIMEOUT] = settings.timeout
    return True


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None]:
    """Bound a benchmark item's setup by the timeout, and start the watch of its device memory before any fixture runs,
    so the baseline is the memory the process held when the case began. The first benchmark item also bounds the
    session's own memory at the host budget and torch's at the device's share of it (`bound_host_memory`,
    `bound_device_memory`); a session of other tests takes no bound."""
    cell = cell_of(item)
    if cell is not None and MACHINE not in item.config.stash:
        item.config.stash[MACHINE] = _host(cell.place).machine
        bound_host_memory()
        bound_device_memory()
    if reason := item.stash.get(PRECISION_ERROR, None):
        raise NamedRefusal(f"unsupported: {reason}, and sub-byte emulation is disabled for benchmarks")
    if cell is not None and (watch := _watch(item)) is not None:
        item.stash[WATCH] = watch
    try:
        with _bound(item, "setup"):
            yield
    except MemoryError as error:
        if cell_of(item) is None or not item.config.getoption("leaderboard"):
            raise
        raise CapacityLimit(f"allocator exhausted during setup: {error}") from error


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None]:
    """Bound a benchmark item's body by the timeout: each input set's inputs placed, the first call of each bounded by
    the protocol's `compile_seconds`, the timed series bounded by `run_seconds` or by its projection past them
    (`Case.time`), and each set's output checked. Then make the row of the passed body, a profile included, bounded by
    `run_seconds`. An overrun fails the call, so pytest reports it in the call's phase."""
    if cell_of(item) is None:
        yield
        return
    protocol = item.config.stash[PROTOCOL]
    try:
        with _bound(item, "body"):
            yield
        with _bounded(item, protocol.run_seconds, "run"):
            item.stash[ROW] = _measured(item)
    except MemoryError as error:
        if not item.config.getoption("leaderboard"):
            raise
        raise CapacityLimit(f"allocator exhausted during execution: {error}") from error


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None]:
    """Bound a benchmark item's teardown by the timeout, then free its device memory once pytest has torn its fixtures
    down, so the next item starts empty."""
    with _bound(item, "teardown"):
        try:
            yield
        finally:
            if cell_of(item) is not None:
                _release(item)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if session.exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED and session.config.stash.get(RESUMED, 0):
        session.exitstatus = pytest.ExitCode.OK
    if session.config.option.collectonly:
        return
    rows = session.config.stash[RECORDER].rows
    scaled = scaling.summaries(rows)
    if rows and (target := _result(session.config)) is not None:
        archive = session.config.stash.get(CHECKPOINT, None)
        write_json([*rows, *scaled], target, checkpoint=archive.output(target.name) if archive else None)
        log.info("wrote the benchmark rows to %s", target)
    if (lock := session.config.stash.get(LOCK, None)) is not None:
        lock.release()


@pytest.fixture
def host(cell: Cell) -> Host:
    """The host whose device runs this cell."""
    return _host(cell.place)


@pytest.fixture
def machine(host: Host) -> Machine:
    """The machine running this cell."""
    return host.machine


@pytest.fixture
def cell(request: pytest.FixtureRequest) -> Cell:
    """What this test runs: its language, size class, number type and device."""
    return request.param


@pytest.fixture
def size_class(cell: Cell) -> str:
    """The size class of this test."""
    return cell.size


def _check_capacity(common: Common, cell: Cell, machine: Machine) -> None:
    sizes = common.at(cell.size)
    moved = common.required_bytes(sizes)
    room = host_memory_room()
    budget = int(MEMORY_SHARE * min(machine.memory_bytes or room, room))
    if moved > budget:
        raise CapacityLimit(f"estimated {moved:.0f} bytes for {sizes}, budget {budget} bytes of {room} free")


def _admit_board(common: Common, cell: Cell, machine: Machine) -> None:
    sizes = common.at(cell.size)
    for axis, minimum in common.minimum_extent.items():
        if sizes[axis] < minimum:
            raise NamedRefusal(f"{axis}={sizes[axis]} requires at least {minimum}")
    for axis, multiple in common.extent_multiple.items():
        if sizes[axis] % multiple:
            raise NamedRefusal(f"{axis}={sizes[axis]} requires a multiple of {multiple}")
    for spec in common.inputs.values():
        if spec.distribution == "codes" and any(sizes[axis] != common.largest[axis] for axis in spec.shape):
            raise NamedRefusal(f"the exhaustive {spec.dtype} code input requires its declared shape")
    if cell.language in common.unsupported:
        raise NamedRefusal(common.unsupported[cell.language])
    if cell.kind is not None and cell.kind not in common.types_for(cell.language):
        raise NamedRefusal(f"no {cell.kind} implementation declared for {cell.language} on this problem")
    _check_capacity(common, cell, machine)


@pytest.fixture
def case(request: pytest.FixtureRequest, cell: Cell, machine: Machine, host: Host) -> Case:
    """The run of this test, which the plugin keeps to record it. `machine` is set up so every row names the machine."""
    if request.config.getoption("leaderboard"):
        _admit_board(_common(request.node), cell, machine)
    elif request.config.getoption("bench_size") == "decades":
        _check_capacity(_common(request.node), cell, machine)
    ran = request.config.stash.setdefault(RAN, set())
    run = (request.path, cell.language, None if cell.place is None else cell.place.index)
    if not isinstance(item := request.node, pytest.Function):
        raise TypeError(f"{item.nodeid} takes a case, which only a version's test has")
    built = Case(item=item, cell=cell, host=host, cold=run not in ran)
    if not built.data.empty_work:
        ran.add(run)
    request.node.stash[CASE] = built
    return built


@pytest.fixture
def data(case: Case) -> Data:
    """The inputs, expected output and tolerance at this test's size class."""
    return case.data


@pytest.fixture
def bench(case: Case) -> Bench:
    """Wrap the call to time: `bench(fn)(*args)` runs it once and returns its result."""
    return case.bench


def _default_sizes(common: Common, config: pytest.Config, place: Place | None) -> tuple[str, ...]:
    """The size classes a session runs for one example.

    They are `small` and the largest timed size the memory allows; exactly the classes `--bench-size` names that the
    example has; or the one size `--bench-set` names. Under `--bench-ladder` they are the rungs of the ladder that ends
    at the timed size, and nothing for an example without one; under `--bench-grid` the cells of its grid."""
    if config.getoption("leaderboard"):
        return (common.fixed_size,) if common.fixed_size else common.scaled_sizes(config.stash[LEADERBOARD_SIZES])
    if config.getoption("bench_grid"):
        return common.cells(_host(place).machine.memory_bytes)
    if (chosen := config.getoption("bench_set")) is not None:
        try:
            common.at(SET + chosen)
        except ValueError as error:
            raise pytest.UsageError(f"invalid --bench-set {chosen!r}: {error}") from error
        return (SET + chosen,)
    if (named := config.getoption("bench_size")) not in (None, "auto"):
        if named == "decades":
            try:
                return common.decades()
            except ValueError as error:
                raise pytest.UsageError(str(error)) from error
        return tuple(name for name in named.split(",") if name in common.sizes)
    timed = common.timed_size(_host(place).machine.memory_bytes)
    if config.getoption("bench_ladder"):
        return tuple(common.ladder(timed))
    return tuple(dict.fromkeys(("small", timed)))


def _missing_import(version: Path) -> str | None:
    """The first top-level module that `version` imports and this environment does not have."""
    for node in ast.parse(version.read_text()).body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module is not None:
            modules = [node.module]
        else:
            continue
        for module in modules:
            root = module.partition(".")[0]
            if importlib.util.find_spec(root) is None:
                return root
    return None


def _device_label(item: pytest.Item, placed: Placement) -> str:
    """The name of the device an item ran on: the label the session's DEVICES gives it, else the name its records
    give."""
    place = _cell(item).place
    return placed.device if place is None else place.label


def _device_index(item: pytest.Item, machine: Machine) -> int | None:
    """The position of the device an item runs on in the session's DEVICES, so each device of one machine is its own
    row; the machine's index for an item that takes no device."""
    place = _cell(item).place
    return machine.index if place is None or place.host is not None else place.index


def _watch(item: pytest.Item) -> Watch | None:
    """The device memory watch of an item that runs in this process: None for a language timed in a child process, whose
    device memory this process cannot read, and where the host reads no device memory."""
    if languages.get(_language(item)).clock is languages.Clock.CHILD:
        return None
    host = _host(_cell(item).place)
    host.timer.synchronize()
    memory = host.memory
    return None if memory is None else memory.watch()


def _peak_device_bytes(item: pytest.Item, placed: Placement) -> int | None:
    """The peak device memory of an item's run, None where no watch ran and for a call placed on the CPU."""
    watch = item.stash.get(WATCH, None)
    if watch is None or placed.ran_on is RanOn.CPU:
        return None
    return watch.peak_bytes


def _row(item: pytest.Item, status: str, error: str | None = None) -> Row:
    """The row of one item's run: its example, language, machine, size class and the file's sizes, with the verdict and
    the max error of its check when it ran one."""
    version = item.path
    entry, workload, tokens = item.config.stash[COLLECTED_SOURCE][version]
    try:
        unchanged = (entry, workload) == version_source(version)
    except FileNotFoundError, tomllib.TOMLDecodeError:
        unchanged = False
    common = _common(item)
    cell = _cell(item)
    size_class = cell.size
    sizes = common.at(size_class)
    machine = _host(cell.place).machine
    case = item.stash.get(CASE, None)
    language = cell.language
    placed = UNPLACED if status == "empty" else _placed(case, machine)
    first_call = None if case is None or status == "empty" else case.bench.first_call_ns
    placed_build = None if cell.place is None else cell.place.build
    build = Build.of(driver=machine.driver) if placed_build is None else placed_build(language)
    return Row(
        **asdict(build),
        arch=machine.arch,
        bytes=case.data.work.bytes if case is not None else 0,
        cpu=machine.cpu,
        cpu_allocation=machine.cpu_allocation if machine.kind == RanOn.CPU or placed.ran_on == RanOn.CPU else None,
        device=_device_label(item, placed),
        device_index=_device_index(item, machine),
        empty_shape=case.data.empty_shape if case is not None and status == "empty" else None,
        error=error,
        example=common.name,
        folder=common.folder.name,
        host_gpus=tuple(
            name
            for place in item.config.stash.get(DEVICES, ())
            if isinstance(place, Place) and place.host is not None and (name := place.host.machine.gpu)
        ),
        first_call_cold=case.cold if case is not None and first_call is not None else None,
        first_call_ns=first_call,
        flop=case.data.work.flop if case is not None else common.work.ops(sizes),
        gpu=machine.gpu,
        kernelbench_id=common.kernelbench_id,
        kernelbench_level=common.kernelbench_level,
        kind=languages.get(language).kind,
        language=language,
        machine=machine.name,
        max_error=None if case is None else case.max_error,
        max_ulp=None if case is None else case.max_ulp,
        input_sets=None if case is None else len(case.drawn),
        prepared=None if case is None else case.bench.prepared,
        measured_at=datetime.now(UTC).isoformat(timespec="seconds"),
        peak_device_bytes=_peak_device_bytes(item, placed),
        ran_on=placed.ran_on,
        requested_kind=(
            machine.kind
            if cell.place is not None or NATIVE_PRECISION in item.stash
            else common.expected(language, machine.vendor)
            if status == "empty"
            else None
        ),
        native_precision=item.stash.get(NATIVE_PRECISION, None),
        size_class=size_class,
        sparsity=cell.sparsity,
        sparse_input=common.sparse_input,
        storage_bytes=case.data.storage_bytes if case and common.sparse_input else None,
        metadata_bytes=case.data.metadata_bytes if case and common.sparse_input else None,
        pack_ns=case.data.pack_ns if case and common.sparse_input else None,
        product_route=case.data.product_route if case and common.sparse_input else None,
        input_hashes=tuple(d.checked_input_hash() for d in case.drawn)
        if case and common.sparse_input and status == "correct"
        else None,
        packed_inputs=tuple(d.packing() for d in case.drawn) if case and common.sparse_input else None,
        check_schedules=tuple(d.check_schedule for d in case.drawn)
        if case and any(d.check_schedule is not None for d in case.drawn)
        else None,
        input_nnz=sum(d.input_nnz for d in case.drawn) if case and common.sparse_input else None,
        input_elements=sum(d.input_elements for d in case.drawn) if case and common.sparse_input else None,
        dtype=cell.kind or next(iter(common.inputs.values())).dtype,
        input_revision=common.input_revision,
        source_sha256=entry,
        workload_sha256=workload if unchanged else None,
        source_changed=not unchanged,
        resume_sha256=item.stash.get(RESUME_KEY, None),
        oracle_status=item.stash.get(ORACLE_STATUS, None),
        status=status,
        tokens_implementation=size_geomean(tokens.implementation),
        tokens_kernel=size_geomean(tokens.kernel),
        tokens_lexical=tokens.lexical,
        cyclomatic_kernel=tokens.cyclomatic_kernel,
        cyclomatic_implementation=tokens.cyclomatic_implementation,
        tokens_unavailable=tokens.unavailable,
        tokens_zstd=tokens.zstd_bytes,
        vendor=machine.vendor,
        seed=common.seed,
        session=item.config.getoption("--bench-session"),
    )


def _common(item: pytest.Item) -> Common:
    """The facts of the item's example, with the session's seed (`--bench-seed`) in place of its own."""
    return replace(
        Common.load(item.path.parent, _cell(item).problem),
        seed=item.config.getoption("bench_seed"),
        sparsity=_cell(item).sparsity,
    )


def _with_steady(row: Row, measurement: Measurement) -> Row:
    """`row` with the steady series of `measurement`, unchanged for a callee that cannot batch."""
    if (steady := measurement.steady) is None:
        return row
    return replace(
        row,
        steady_batch_calls=measurement.batch_calls,
        steady_clock_mhz=None if (window := measurement.steady_metered) is None else window.clock_mhz,
        post_batch_clock_mhz=None if (after := measurement.post_batch_metered) is None else after.clock_mhz,
        post_batch_ns=None if (post := measurement.post_batch) is None else post.median_ns,
        post_batch_samples_ns=None if post is None else post.samples,
        steady_batch_ns=measurement.batch_ns,
        steady_stable=steady.stable,
        steady_calls_per_second=(
            measurement.batch_calls * len(measurement.batch_ns) * 1e9 / sum(measurement.batch_ns)
            if measurement.batch_calls and measurement.batch_ns and sum(measurement.batch_ns)
            else None
        ),
        steady_drift=steady.drift,
        steady_effective=steady.effective_n,
        steady_median_ns=steady.median_ns,
        steady_samples_ns=steady.samples,
    )


def _light(item: pytest.Item, case: Case, row: Row) -> Light | None:
    """The row's share of its device's speed of light, None for a call that did not run on a GPU or a host with no peak
    (`kbench.light`). The time is the cold median and the steady median, the clock the series' mean clock."""
    peak = item.config.stash.get(PEAKS, {}).get(case.host)
    if peak is None or row.ran_on != RanOn.GPU or row.median_ns is None:
        return None
    return light(
        peak,
        bytes_moved=row.bytes,
        flop=row.flop,
        cold_ns=row.median_ns,
        steady_ns=row.steady_median_ns,
        dtype=row.dtype,
        clock_mhz=row.clock_mhz if row.clock_mode is None else None,
        direct=_common(item).work.direct,
    )


def _clock(item: pytest.Item) -> str:
    """The clock that reads a row's median: `child` for a language whose child process times each call, else `host`."""
    return "child" if languages.get(_language(item)).clock is languages.Clock.CHILD else "host"


def _measured(item: pytest.Item) -> Row:
    """The row of a passed run, the one place, with `_row`, where a row's fields and status are assembled. Its status is
    `correct` when the size class checked the output of every input set that ran, `loose` when a checked output is
    outside the example's agreement bound, and `timed` when no oracle ran at that class; a run placed on a device its
    language does not expect is `failed` and was not timed. The body timed the calls of its sets in turn (`Case.time`)
    on the host clock of every language, so no row is ranked on a device counter another row lacks, and checked each
    set's output after the timed series. The row keeps the conditions the device showed and a verdict on the drift, the
    sample is never discarded. Under `--bench-profile` the row then takes the profile of the first set's callee, which
    runs once more after the check and carries the device counters."""
    case = item.stash.get(CASE, None)
    if case is not None and case.data.empty_shape is not None:
        item.stash[ORACLE_STATUS] = "empty"
        return _row(item, "empty")
    status = "timed" if case is None or not case.checked else "loose" if case.loose else "correct"
    if (refusal := _misplaced(item, case)) is not None:
        return _row(item, "failed", refusal)
    if case is not None and case.checked:
        item.stash[ORACLE_STATUS] = status
    if case is None or (measurement := case.measurement) is None or (harness := case.harness) is None:
        return _row(item, status)
    protocol = item.config.stash[PROTOCOL]
    stats = measurement.host
    work = case.data.work
    windows = measurement.warm_metered, measurement.steady_metered, measurement.post_batch_metered, measurement.metered
    modes = {m.clock_mode for m in windows if m is not None and m.clock_mode is not None}
    if len(modes) > 1:
        raise ValueError("Clock sampling method changed during measurement")
    row = replace(
        _row(item, status),
        clock_mode=next(iter(modes), None),
        achieved_gb_s=work.bytes / stats.median_ns,
        achieved_tflop_s=work.flop / stats.median_ns / 1e3,
        clock=_clock(item),
        clock_mhz=None if (metered := measurement.metered) is None else metered.clock_mhz,
        conditions=measurement.conditions,
        drift=stats.drift,
        harness=harness,
        harness_sha=harness.digest(),
        median_ns=stats.median_ns,
        p10_ns=stats.p10_ns,
        p90_ns=stats.p90_ns,
        rcv=stats.rcv,
        rejected=not protocol.drift_low <= stats.drift <= protocol.drift_high,
        samples_effective=stats.effective_n,
        samples_ns=stats.samples,
        stable=stats.stable,
        warm_clock_mhz=None if (warm := measurement.warm_metered) is None else warm.clock_mhz,
        warm_energy_j=None if warm is None or warm.joules is None else warm.joules / measurement.warm_calls,
        warmup_calls=measurement.warm_calls,
        calibration_batches=case.calibration_batches,
        warm_ns=measurement.warm_ns,
        warm_samples_ns=measurement.warm_samples_ns,
    )
    row = _with_steady(row, measurement)
    found = _light(item, case, row)
    row = replace(row, light=found, status=verdict(status, found))
    if not item.config.getoption("bench_profile"):
        return row
    return replace(row, **asdict(_profile(item, case, case.callees[0])))


def _profile(item: pytest.Item, case: Case, callee: Callee[None]) -> ProfileFields:
    """The profile of the call the protocol timed, run once more inside one native window. A host with no window for the
    call, or a window that fails to open (mainboard raises ValueError when a tracer has no collector), names its reason
    in the row instead."""
    receipt = _result(item.config)
    artifact = None if receipt is None else artifact_path(receipt, item.nodeid)
    try:
        window = case.host.profile(_language(item), callee, artifact)
    except (RuntimeError, ValueError) as error:
        return ProfileFields.unavailable(error)
    fields = ProfileFields.of(window, case.data.work)
    if artifact is not None and receipt is not None and artifact.is_file():
        return replace(fields, profile_artifact=artifact.relative_to(receipt.parent).as_posix())
    return fields


def _keep(config: pytest.Config) -> None:
    """Write the rows so far to the session's file, atomically, so a session killed before its end keeps the items it
    finished; the session's end writes them again with the scaling summaries."""
    if (target := _result(config)) is None:
        return
    archive = config.stash.get(CHECKPOINT, None)
    write_json(config.stash[RECORDER].rows, target, checkpoint=archive.output(target.name) if archive else None)


def _result(config: pytest.Config) -> Path | None:
    """The file this session writes its rows to, named once for the session, or None when `--bench-json` names none
    or `--bench-disable` measures nothing."""
    if (named := config.getoption("bench_json")) is None or config.getoption("bench_disable"):
        return None
    if (target := config.stash.get(RESULT, None)) is None:
        target = config.stash[RESULT] = _result_path(named, config.stash.get(MACHINE, UNKNOWN_MACHINE))
    return target


def _cleanup_failure(item: pytest.Item, failure: Row) -> Row:
    """Keep the first failure and completed measurements when cleanup also fails."""
    previous = item.stash.get(ROW, None)
    if previous is None:
        return failure
    return replace(
        failure,
        error=f"{previous.error}. Cleanup also failed with {failure.error}" if previous.error else failure.error,
        status=previous.status if previous.status in {"failed", "timeout"} else failure.status,
        bytes=previous.bytes,
        device=previous.device,
        ran_on=previous.ran_on,
        first_call_cold=previous.first_call_cold,
        first_call_ns=previous.first_call_ns,
        oracle_status=previous.oracle_status or failure.oracle_status,
        max_error=previous.max_error,
        max_ulp=previous.max_ulp,
        input_sets=previous.input_sets,
        prepared=previous.prepared,
        peak_device_bytes=previous.peak_device_bytes,
    )


def _verdict(item: pytest.Item, call: pytest.CallInfo[None]) -> Row:
    """The row of one phase: the measured row of a passed call, else the status that the exception it raised
    names. An overrun in any phase is `timeout`."""
    if call.excinfo is None:
        return item.stash[ROW]
    exc = call.excinfo.value
    match exc:
        case Overrun():
            if call.when != "teardown":
                item.stash[TIMEOUT] = min(item.stash.get(TIMEOUT, exc.seconds) or exc.seconds, exc.seconds)
            return _row(item, "timeout", exc.reason)
        case CapacityLimit():
            return _row(item, "capacity", _error_text(exc))
        case NamedRefusal():
            return _row(item, "unsupported", _error_text(exc))
        case pytest.skip.Exception() if getattr(item, "originalname", None) == UNSUPPORTED:
            return _row(item, "unsupported", _error_text(exc))
        case pytest.skip.Exception():
            return _row(item, "skipped", _error_text(exc))
        case _:
            return _row(item, "failed", _error_text(exc))


def _language(item: pytest.Item) -> str:
    """The language an item times: its file's own, or one derived from it."""
    return _cell(item).language


def _bound(item: pytest.Item, phase: str) -> AbstractContextManager[None]:
    """The timeout of a benchmark item as the bound on its setup or teardown.

    Those make and free the inputs; an item with no timeout gets nothing."""
    return _bounded(item, item.stash[TIMEOUT], phase) if TIMEOUT in item.stash else nullcontext()


def _misplaced(item: pytest.Item, case: Case | None) -> str | None:
    """Why a run is refused when its framework or driver says it ran on a device its language does not expect here.

    A silent CPU fallback is a failed row and not a slow one. So is a run on another vendor's card of the same machine:
    torch's attention on the RTX 3090 stood under the R9700 and the Arc beside it (2026-12-24). A placement that no
    probe can read is no refusal."""
    cell = _cell(item)
    machine = _host(cell.place).machine
    placed = _placed(case, machine)
    if placed.ran_on is RanOn.UNKNOWN:
        return None
    expected = (
        RanOn.of_kind(machine.kind)
        if cell.place is not None or languages.get(cell.language).clock is languages.Clock.KRN
        else _common(item).expected(cell.language, machine.vendor)
    )
    if placed.ran_on != expected:
        return f"ran on {placed.ran_on}, expected {expected}"
    if UNKNOWN in (placed.vendor, machine.vendor) or placed.vendor == machine.vendor:
        return None
    return f"ran on a GPU of {placed.vendor}, expected one of {machine.vendor}"


def _placed(case: Case | None, machine: Machine) -> Placement:
    """Where the first set's call of `case` ran: the placement its foreign driver reported, else the probe's read of a
    Python call, named by the machine's device of that kind."""
    if case is None:
        return UNPLACED
    if case.runs:
        return case.runs[0].placement
    bench = case.bench
    return Placement(device=machine.device(bench.ran_on), ran_on=bench.ran_on, vendor=bench.vendor)


def _error_text(exc: BaseException) -> str:
    """The class name and message of an exception, cut to its first 400 characters."""
    message = str(exc)
    return (f"{type(exc).__name__}: {message}" if message else type(exc).__name__)[:400]


def _result_path(value: str, machine: Machine) -> Path:
    """The file a session writes its rows to. `value` names a folder when it is an existing directory, ends with a
    separator or has no `.json` suffix; the session then gets a file of its own there, named for its machine, the UTC
    time it wrote and a short session id, so no run overwrites another. Any other value is the file itself, or a unique
    file beside it when that file exists. Missing folders are created."""
    target = Path(value)
    folder = resume.output_folder(value)
    if folder != target and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        return target
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return folder / f"{machine.short_name}-{stamp}-{uuid4().hex[:8]}.json"


def _release(item: pytest.Item) -> None:
    """Let go of the item's run and the device memory it holds: forget the call its bench proxy remembers, let the
    device finish its queued work so the launches release their arguments, then collect, empty torch's caches and, for
    an item whose case ran, return the memory pools of its own framework. A framework release that raises is logged
    and ignored, since the item it follows has already been judged. The item's device memory watch stops first, so the
    release is not part of its peak."""
    if (watch := item.stash.get(WATCH, None)) is not None:
        watch.stop()
    case = item.stash.get(CASE, None)
    if case is not None:
        del item.stash[CASE]
        case.release()
        case.host.timer.synchronize()
    gc.collect()
    if (torch := sys.modules.get("torch")) is not None:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if case is not None:
        _release_framework(_language(item))


def _release_framework(language: str) -> None:
    """Run the framework release of `language`. A `RuntimeError` from a driver or a framework is logged, not raised."""
    try:
        languages.get(language).release()
    except RuntimeError as error:
        log.warning("the %s release failed and is ignored: %s", language, error)
