"""The pytest plugin that runs the benchmark examples. Each `_<language>.py` version file of an example folder is a test
module; its `@setup` functions are its tests, and the call a test hands to `bench` is timed once the test's body passed.
It registers under the `pytest11` entry point, so `pytest <examples> --bench-json <path>` (krn's examples are
`tests/bench`) runs it in any environment that has kbench, and it stays out of every other test.
"""

import ast
import fcntl
import functools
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
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import partial
from itertools import product
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from _pytest.outcomes import Failed

from . import languages, scaling
from .callee import Callee
from .common import RUNG, SET, Common, is_version
from .data import Data
from .foreign import Run
from .harness import Harness
from .host import FOREIGN, UNKNOWN_MACHINE, Host, Machine, default
from .marker import Setup
from .memory import Watch
from .placement import UNPLACED, Call, Placement, Probe, RanOn
from .profile import ProfileFields
from .protocol import Measurement, Protocol
from .records import Recorder, Row, Session, exceeded, source_sha256, write_json
from .tokens import Tokens, measure, size_geomean

if TYPE_CHECKING:
    from pytest_timeout import Settings

log = logging.getLogger(__name__)
LOCK_PATH = Path("/tmp/kbench.lock")
# how long past its alarm a phase may still run before the process ends: a phase waiting in native code never sees the
# alarm (an MPS command buffer that never completed, torch cumsum on the M4 Pro, 2026-11-23)
STUCK_SECONDS = 30.0
STUCK_EXIT = 75  # the exit status of a session ended by a stuck phase, EX_TEMPFAIL


class MachineLock:
    """The exclusive advisory lock that keeps benchmark sessions on one host apart: overlapping sessions distort each
    other's timing and exhaust its memory. It is held until `release`, and the kernel drops it with the descriptor even
    if the session dies."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("a")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("waiting for the benchmark machine lock %s, which another session on this host holds", path)
            fcntl.flock(self._file, fcntl.LOCK_EX)

    def release(self) -> None:
        self._file.close()


class Overrun(Failed):
    """A benchmark phase outlived its bound. It is a `Failed`, which pytest reports as that phase's failure and whose
    teardown pytest catches, so the fixtures after it still tear down. No `except Exception` swallows it.

    reason: the row's error, the bound and what it bounded (`exceeded 3 s in the run`)."""

    def __init__(self, seconds: float, bound: str) -> None:
        self.reason = f"{exceeded(seconds)} in the {bound}"
        super().__init__(self.reason)


@contextmanager
def _bounded(item: pytest.Item, seconds: float, bound: str) -> Generator[None]:
    """Raise `Overrun` in the phase that runs once `seconds` pass, and disarm the alarm and restore the handler when the
    phase returns. The alarm is armed only while a phase runs, so pytest's bookkeeping between phases is never cut.

    A phase blocked in native code never sees the alarm, so a watchdog thread ends the process `STUCK_SECONDS` after
    it (`_abandon`), keeping the rows of the items before and a `timeout` row for this one. A bound nested in another
    (the first call's compile bound inside the body's) suspends the outer one, alarm and watchdog, while it runs, and
    the outer one resumes with the time it had left, so a compile never counts against the body."""

    def expire(signum: int, frame: FrameType | None) -> None:
        raise Overrun(seconds, bound)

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

    def __init__(self, item: pytest.Item, overrun: Overrun, seconds: float) -> None:
        self.item = item
        self.overrun = overrun
        self.watchdog = threading.Timer(seconds + STUCK_SECONDS, _abandon, args=(item, overrun))
        self.watchdog.daemon = True
        self.watchdog.start()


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


def _abandon(item: pytest.Item, overrun: Overrun) -> None:
    """End the process whose phase of `item` outlived its alarm in native code.

    The item is recorded as `timeout` and the rows are kept; the interpreter cannot unwind a thread waiting in native
    code, so the process exits at once."""
    item.config.stash[RECORDER].add(_row(item, "timeout", f"{overrun.reason}, stuck in native code"))
    _keep(item.config)
    log.error("%s stuck %.0f s past its timeout in native code; the session ends", item.nodeid, STUCK_SECONDS)
    os._exit(STUCK_EXIT)


class Bench:
    """`bench(fn)` returns a proxy that runs `fn` and returns its result, and remembers the call so the plugin can time
    it once the body passes. A test times one call. `ran_on` is the placement the probe read from the framework right
    after that call, and `first_call_ns` the host time of that call between two calls of `synchronize`. `derive` is
    the transform of a derived language (`kbench.derive`), applied to `fn` before it runs, None for a file's own.
    `compiling` bounds the first call, the one that compiles, by the protocol's `compile_seconds`."""

    def __init__(
        self,
        probe: Probe,
        synchronize: Callable[[], None],
        derive: Callable[[Callable], Callable] | None,
        compiling: Callable[[], AbstractContextManager[None]],
    ) -> None:
        self.probe = probe
        self.synchronize = synchronize
        self.derive = derive
        self.compiling = compiling
        self.ran_on = RanOn.UNKNOWN
        self.timed: Callable[[], None] | None = None
        self.first_call_ns: int | None = None

    def release(self) -> None:
        """Forget the call a test timed, and with it the arguments it holds, device memory included."""
        self.timed = None

    def __call__[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]:
        if self.derive is not None:
            fn = self.derive(fn)

        def proxy(*args: P.args, **kwargs: P.kwargs) -> R:
            if self.timed is not None:
                raise RuntimeError("a test times one call, and this test already benched one")

            def run() -> None:
                fn(*args, **kwargs)

            self.timed = run
            self.synchronize()
            start = time.perf_counter_ns()
            with self.compiling():
                output = fn(*args, **kwargs)
                self.synchronize()
            self.first_call_ns = time.perf_counter_ns() - start
            self.ran_on = self.probe.ran_on(Call(fn=fn, output=output))
            return output

        return proxy


class Case:
    """One test run: the example's data at one size class, the host it runs on, the bench proxy whose call the plugin
    times and probes, and for a version in another language, the run its host opened. `cold` says no earlier test of
    the session ran this version file in this language, so its first call compiles."""

    def __init__(self, *, item: pytest.Item, host: Host, cold: bool) -> None:
        self.version = item.path
        self.cold = cold
        language = _language(item)
        derive = languages.get(language).derive
        protocol = item.config.stash[PROTOCOL]
        self.compiling = partial(_bounded, item, protocol.compile_seconds, "first call")  # its compile and run
        self.bench = Bench(
            host.probe(language),
            host.synchronizer(language),
            None if derive is None else pkgutil.resolve_name(derive),
            self.compiling,
        )
        self.data = Data(_common(item), item.stash[SIZE], item.stash.get(TYPE, None))
        self.host = host
        self.run: Run | None = None

    def release(self) -> None:
        """Forget the call the bench remembers, and close the run this case opened with the device memory it holds."""
        self.bench.release()
        if self.run is not None:
            self.run.close()
            self.run = None


RECORDER = pytest.StashKey[Recorder]()
RESULT = pytest.StashKey[Path]()
DEVICES = pytest.StashKey[
    tuple[tuple[str, object], ...]
]()  # (label, device) pairs a session's conftest lists, in order
PLACE = pytest.StashKey[tuple[int, str, object] | None]()  # the (position, label, device) of one item, None for none
SIZE = pytest.StashKey[str]()
TYPE = pytest.StashKey[str]()  # the number type of an item that runs at one beside its inputs' own
CASE = pytest.StashKey[Case]()
RAN = pytest.StashKey[set[tuple[Path, str]]]()  # the version files, with their languages, a test of this session ran
LANGUAGE = pytest.StashKey[str]()  # the language of an item, its file's own or one derived from it
LOCK = pytest.StashKey[MachineLock]()
MACHINE = pytest.StashKey[Machine]()
TIMEOUT = pytest.StashKey[float]()
_ARMED: list[_Armed] = []  # the bounds in force, innermost last
PROTOCOL = pytest.StashKey[Protocol]()
ROW = pytest.StashKey[Row]()
WATCH = pytest.StashKey[Watch]()  # the device memory watch of an item that runs in this process


class NamedRefusal(pytest.skip.Exception):
    """Raised by a version after it asserts a refusal by name: krn refused the kernel with a named error, or the device
    cannot hold the example's warp. Its row is `unsupported` with the refusal as the reason, never a pass."""

    @staticmethod
    @contextmanager
    def on(error: type[Exception], *, phrase: str, reason: str) -> Iterator[None]:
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


class Refused(pytest.Function):
    """The one item of a size class of a version this environment cannot run: it is skipped, and its row says why."""


class Version(pytest.Module):
    """A version file. Its `@setup` functions are its tests. A language that its common.toml lists as unsupported, or
    whose imports this environment lacks, is never imported: each size class it would run is a `Refused` item. An import
    that a `try` guards and this environment lacks too refuses the file the same way, once pytest reports it."""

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

    def _unsupported(self) -> str | None:
        common = Common.load(self.path.parent)
        language = languages.language_of(self.path)
        if language in common.unsupported:
            return common.unsupported[language]
        if (missing := _missing_import(self.path)) is not None:
            return f"{missing} is not installed in this environment"
        return None


class Foreign(pytest.File):
    """A version file in a language other than Python. Its host's run is one item per size class of the example's
    default sizes, as a Python version's test is. A language its common.toml lists as unsupported, or whose host reports
    missing here, is refused the same way."""

    def collect(self) -> Iterator[pytest.Item]:
        language = languages.language_of(self.path)
        common = Common.load(self.path.parent)
        if (reason := common.unsupported.get(language) or FOREIGN[self.path.suffix].missing()) is not None:
            yield from _refused(self, reason)
            return
        for size in _default_sizes(common, self.config):
            item = pytest.Function.from_parent(self, name=f"{language}[{size}]", callobj=_foreign)
            item.stash[SIZE] = size
            yield item


def _refused(collector: pytest.Collector, reason: str) -> Iterator[Refused]:
    """One `Refused` item per default size class of the example, each of which skips with `reason`."""

    def refused(machine: Machine) -> None:
        pytest.skip(reason)

    for size in _default_sizes(Common.load(collector.path.parent), collector.config):
        item = Refused.from_parent(collector, name=f"unsupported[{size}]", callobj=refused)
        item.stash[SIZE] = size
        yield item


def _foreign(case: Case) -> None:
    """The test of a version in another language: its host opens the run and checks its output, and the plugin times the
    run's callee once the test passed."""
    run = FOREIGN[case.version.suffix]
    with case.compiling():  # the version's build, a Mojo binary
        run.build(case.version)
    # its inputs written and its child started, which loads them onto the device: gigabytes take longer than any
    # compile, so they run under the item's timeout, not the compile bound
    case.run = run.open(case.version, case.data, case.host)
    with case.compiling():  # its first call, which JIT-compiles a Julia kernel
        case.run.execute()
    case.run.verify(case.data)


def pytest_addoption(parser: pytest.Parser) -> None:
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
        help="run only the versions of these languages, comma-separated with no spaces (a -k expression with spaces "
        "does not survive a task's passthrough); each unsupported or unimportable one still gets its own refused row",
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
        metavar="CAMPAIGN:ENVIRONMENT:REPLICATE:ORDER",
        help="the campaign session this process is, which every row carries; the campaign runner sets it",
    )
    parser.addoption("--bench-no-lock", action="store_true", help="skip the machine lock, for tests")
    parser.addoption(
        "--bench-compile-seconds",
        type=float,
        help="the bound on a version's body, its compile included, in place of the protocol's; a campaign's unrecorded "
        "first round lifts it so the caches fill once",
    )
    parser.addoption(
        "--bench-size",
        metavar="CLASS,...",
        help="run exactly these size classes (small, mid, kb), comma-separated, in place of small and the timed size "
        "the device memory allows; an example without one has no item for it",
    )
    parser.addoption(
        "--bench-set",
        metavar="AXIS=EXTENT,...",
        help="run one size this run names: the example's largest size class with these sizes over it, a row sized "
        "set:<axis>=<extent>,...; an axis the example lacks is refused",
    )
    parser.addoption(
        "--bench-seed",
        type=int,
        help="draw the inputs from this seed in place of the example's, which every row records",
    )


def pytest_configure(config: pytest.Config) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    # Triton's autotuner keeps its choice on disk, as Helion's does: a campaign's unrecorded first round tunes, and the
    # recorded rounds, held to the 10 s compile bound, read the choice back instead of tuning again
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    config.stash[RECORDER] = Recorder()
    lifted = config.getoption("bench_compile_seconds")
    config.stash[PROTOCOL] = Protocol() if lifted is None else Protocol(compile_seconds=lifted)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the items of the languages `--bench-languages` names, and deselect the rest by name."""
    if (chosen := config.getoption("bench_languages")) is None:
        return
    wanted = set(chosen.split(","))
    kept = [item for item in items if SIZE not in item.stash or _language(item) in wanted]
    deselected = [item for item in items if item not in kept]
    items[:] = kept
    config.hook.pytest_deselected(items=deselected)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Hold the machine lock from collection on, once a benchmark item exists, so that another benchmark session on this
    host waits for it. A session of other tests takes no lock."""
    if session.config.getoption("bench_no_lock") or LOCK in session.config.stash:
        return
    if any(SIZE in item.stash for item in session.items):
        session.config.stash[LOCK] = MachineLock(LOCK_PATH)


def pytest_collect_file(file_path: Path, parent: pytest.Collector) -> pytest.Collector | None:
    """A version file: an underscore-named module, or a file of a language the host registry runs, in an example's
    folder (`is_version`). Its language must be in the registry, so collection stops at a file naming an unknown one."""
    if not is_version(file_path):
        return None
    languages.get(languages.language_of(file_path))
    if file_path.suffix in FOREIGN:
        return Foreign.from_parent(parent, path=file_path)
    return Version.from_parent(parent, path=file_path)


def pytest_pycollect_makeitem(collector: pytest.Collector, name: str) -> list[pytest.Function] | None:
    """Each `@setup` function becomes one test per size class it runs at, and one per device when it takes a `device`
    argument: the devices the session's conftest lists under DEVICES, each with its label and its position."""
    if not isinstance(collector, Version) or not isinstance(obj := getattr(collector.obj, name), Setup):
        return None
    takes_device = "device" in inspect.signature(obj.function).parameters
    devices = collector.config.stash.get(DEVICES, ()) if takes_device else ()
    places = [(index, label, device) for index, (label, device) in enumerate(devices)]
    if devices and (named := collector.config.getoption("--bench-places")):
        places = [place for place in places if place[1] in named.split(",")]
        if not places:
            labels = ", ".join(label for label, _ in devices)
            raise pytest.UsageError(f"--bench-places={named} names none of the devices: {labels}")
    places = places or [None]
    items = []
    common = Common.load(collector.path.parent)
    own = languages.language_of(collector.path)
    # a derived language runs the same tests with its transform; one the example lists as unsupported runs none
    runs = [own, *(name for name in languages.derived(own) if name not in common.unsupported)]
    for language in runs:
        # a version written for every number type of its example runs once more at each of them
        kinds = [None, *common.types] if language in common.typed else [None]
        for size, kind, place in product(_sizes_to_run(obj, common, collector.config), kinds, places):
            label = f"{size}{'' if kind is None else f'-{kind}'}{'' if place is None else f'-{place[1]}'}"
            label = label if language == own else f"{language}-{label}"
            item = pytest.Function.from_parent(
                collector, name=f"{name}[{label}]", callobj=obj.function, originalname=name
            )
            item.stash[SIZE] = size
            item.stash[PLACE] = place
            item.stash[LANGUAGE] = language
            if kind is not None:
                item.stash[TYPE] = kind
            for word in (language, size, kind or "native", *common.topics):
                item.add_marker(mark(collector.config, word))
            items.append(item)
    return items


def mark(config: pytest.Config, word: str) -> pytest.MarkDecorator:
    """The mark named `word`, registered on first use, so `-m "krn and softmax and mid"` selects by language, topic,
    size and type."""
    name = re.sub(r"\W", "_", word)
    config.addinivalue_line("markers", f"{name}: a benchmark item's language, size, type, topic or device")
    return getattr(pytest.mark, name)


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    """Record one row per benchmark item, once its teardown has reported. The verdict of its setup or call waits for
    that report, so a teardown that overruns replaces it with `timeout` and the item keeps a single row."""
    if SIZE not in item.stash or (call.when == "setup" and call.excinfo is None):
        return
    if call.when != "teardown":
        item.stash[ROW] = _verdict(item, call)
    elif (overrun := _overrun(call)) is not None:
        item.config.stash[RECORDER].add(_row(item, "timeout", overrun.reason))
        _keep(item.config)
    elif (row := item.stash.get(ROW, None)) is not None:
        item.config.stash[RECORDER].add(row)
        _keep(item.config)


@pytest.hookimpl(optionalhook=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> bool | None:
    """Bound each phase of a benchmark item by the timeout, in place of pytest-timeout's alarm, which would cover the
    whole item and fire wherever the item stands. Any other item keeps pytest-timeout's alarm."""
    if SIZE not in item.stash:
        return None
    item.stash[TIMEOUT] = settings.timeout
    return True


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None]:
    """Bound a benchmark item's setup by the timeout, and start the watch of its device memory before any fixture runs,
    so the baseline is the memory the process held when the case began."""
    if SIZE in item.stash and (watch := _watch(item)) is not None:
        item.stash[WATCH] = watch
    with _bound(item, "setup"):
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None]:
    """Bound a benchmark item's body by the timeout (its inputs placed and its output checked; the first call inside it
    is bounded by the protocol's `compile_seconds`), then measure the call once the body passed, bounded by
    `run_seconds`. Either overrun fails the call, so pytest reports it in the call's phase."""
    if SIZE not in item.stash:
        yield
        return
    protocol = item.config.stash[PROTOCOL]
    with _bound(item, "body"):
        yield
    with _bounded(item, protocol.run_seconds, "run"):
        item.stash[ROW] = _measured(item)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None]:
    """Bound a benchmark item's teardown by the timeout, then free its device memory once pytest has torn its fixtures
    down, so the next item starts empty."""
    with _bound(item, "teardown"):
        try:
            yield
        finally:
            if SIZE in item.stash:
                _release(item)


def pytest_sessionfinish(session: pytest.Session) -> None:
    rows = session.config.stash[RECORDER].rows
    scaled = scaling.summaries(rows)
    if (target := _result(session.config)) is not None:
        write_json([*rows, *scaled], target)
        log.info("wrote the benchmark rows to %s", target)
    if (lock := session.config.stash.get(LOCK, None)) is not None:
        lock.release()


@pytest.fixture(scope="session")
def host() -> Host:
    """The host the runs measure on, whose clock and thermal guard time them."""
    return default()


@pytest.fixture(scope="session")
def machine(request: pytest.FixtureRequest, host: Host) -> Machine:
    """The machine of the session, kept on the session for every row to name."""
    request.config.stash[MACHINE] = host.machine
    return host.machine


@pytest.fixture
def size_class(request: pytest.FixtureRequest) -> str:
    """The size class of this test."""
    return request.node.stash[SIZE]


@pytest.fixture
def case(request: pytest.FixtureRequest, size_class: str, machine: Machine, host: Host) -> Case:
    """The run of this test, which the plugin keeps to record it. `machine` is set up so every row names the machine."""
    ran = request.config.stash.setdefault(RAN, set())
    run = (request.path, _language(request.node))
    built = Case(item=request.node, host=host, cold=run not in ran)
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


def _sizes_to_run(setup: Setup, common: Common, config: pytest.Config) -> tuple[str, ...]:
    """The size classes of a test: its own `sizes`, else the session's default for its example.

    In a ladder session a test with its own `sizes` climbs the ladder only when they name the timed class the ladder
    ends at, and in a grid session it runs the grid only when they name `kb`, the sizes the grid is laid over."""
    default = _default_sizes(common, config)
    if not setup.sizes:
        return default
    if config.getoption("bench_grid"):
        return default if "kb" in setup.sizes else ()
    if config.getoption("bench_ladder"):
        return tuple(size for size in default if size.partition(RUNG)[0] in setup.sizes)
    return setup.sizes


def _default_sizes(common: Common, config: pytest.Config) -> tuple[str, ...]:
    """The size classes a session runs for one example unless a test names its own.

    They are `small` and the largest timed size the memory allows; exactly the classes `--bench-size` names that the
    example has; or the one size `--bench-set` names. Under `--bench-ladder` they are the rungs of the ladder that ends
    at the timed size, and nothing for an example without one; under `--bench-grid` the cells of its grid."""
    if config.getoption("bench_grid"):
        return common.cells(default().machine.memory_bytes)
    if (chosen := config.getoption("bench_set")) is not None:
        common.at(SET + chosen)  # an axis the example lacks is refused at collection
        return (SET + chosen,)
    if (named := config.getoption("bench_size")) is not None:
        return tuple(name for name in named.split(",") if name in common.sizes)
    timed = common.timed_size(default().machine.memory_bytes)
    if config.getoption("bench_ladder"):
        return tuple(common.ladder(timed))
    return tuple(dict.fromkeys(("small", timed)))


def _missing_import(version: Path) -> str | None:
    """The first top-level module that `version` imports and this environment does not have."""
    for node in ast.parse(version.read_text()).body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules = [node.module]
        else:
            continue
        for module in modules:
            root = module.partition(".")[0]
            if importlib.util.find_spec(root) is None:
                return root
    return None


@functools.cache
def _tokens(version: Path) -> Tokens:
    """The size of a version file, measured once for the size classes it runs at."""
    return measure(version)


def _device_label(item: pytest.Item, placed: Placement) -> str:
    """The name of the device an item ran on: the label the session's DEVICES gives it, else the name its records
    give."""
    place = item.stash.get(PLACE, None)
    return placed.device if place is None else place[1]


def _device_index(item: pytest.Item, machine: Machine) -> int | None:
    """The position of the device an item runs on in the session's DEVICES, so each device of one machine is its own
    row; the machine's index for an item that takes no device."""
    place = item.stash.get(PLACE, None)
    return machine.index if place is None else place[0]


def _watch(item: pytest.Item) -> Watch | None:
    """The device memory watch of an item that runs in this process: None for a language timed in a child process, whose
    device memory this process cannot read, and where the host reads no device memory."""
    if languages.get(_language(item)).clock is languages.Clock.CHILD:
        return None
    host = default()
    host.timer.synchronize()  # the timer's flush buffer is made on first use, so it is built before the baseline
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
    common = _common(item)
    size_class = item.stash[SIZE]
    sizes = common.at(size_class)
    machine = item.config.stash.get(MACHINE, UNKNOWN_MACHINE)
    tokens = _tokens(version)
    case = item.stash.get(CASE, None)
    language = _language(item)
    placed = _placed(case, machine)
    return Row(
        arch=machine.arch,
        bytes=common.work.moved(sizes, item.stash.get(TYPE, None)),
        cpu=machine.cpu,
        device=_device_label(item, placed),
        device_index=_device_index(item, machine),
        error=error,
        example=common.folder.name,
        first_call_cold=None if case is None or case.bench.first_call_ns is None else case.cold,
        first_call_ns=None if case is None else case.bench.first_call_ns,
        flop=common.work.ops(sizes),
        gpu=machine.gpu,
        kernelbench_id=common.kernelbench_id,
        kernelbench_level=common.kernelbench_level,
        kind=languages.get(language).kind,
        language=language,
        machine=machine.name,
        max_error=None if case is None else case.data.last_error,
        max_ulp=None if case is None else case.data.last_ulp,
        measured_at=datetime.now(UTC).isoformat(timespec="seconds"),
        peak_device_bytes=_peak_device_bytes(item, placed),
        ran_on=placed.ran_on,
        size_class=size_class,
        dtype=item.stash.get(TYPE, None) or next(iter(common.inputs.values())).dtype,
        source_sha256=source_sha256(version),
        status=status,
        tokens_implementation=size_geomean(tokens.implementation),
        tokens_kernel=size_geomean(tokens.kernel),
        tokens_lexical=tokens.lexical,
        tokens_unavailable=tokens.unavailable,
        tokens_zstd=tokens.zstd_bytes,
        vendor=machine.vendor,
        seed=common.seed,
        session=None if (session := item.config.getoption("--bench-session")) is None else Session.parse(session),
    )


def _common(item: pytest.Item) -> Common:
    """The facts of the item's example, with the seed `--bench-seed` names in place of its own."""
    common = Common.load(item.path.parent)
    seed = item.config.getoption("bench_seed")
    return common if seed is None else replace(common, seed=seed)


def _with_steady(row: Row, measurement: Measurement) -> Row:
    """`row` with the steady series of `measurement`, unchanged for a callee that cannot batch."""
    if (steady := measurement.steady) is None:
        return row
    return replace(
        row,
        steady_batch_calls=measurement.batch_calls,
        steady_drift=steady.drift,
        steady_effective=steady.effective_n,
        steady_median_ns=steady.median_ns,
        steady_samples_ns=steady.samples,
    )


def _clock(item: pytest.Item) -> str:
    """The clock that reads a row's median: `child` for a language whose child process times each call, else `host`."""
    return "child" if languages.get(_language(item)).clock is languages.Clock.CHILD else "host"


def _measured(item: pytest.Item) -> Row:
    """The row of a passed run. Its status is `correct` when the size class checked the output, `loose` when the checked
    output is outside the example's agreement bound, and `timed` when no oracle ran at that class; a run placed on a
    device its language does not expect is `failed` and is not timed. The
    protocol times the callee of the run, or the call the body benched when it benched one, on the host clock of every
    language, so no row is ranked on a device counter another row lacks. The row keeps the conditions the device showed
    and a verdict on the drift, the sample is never discarded. Under `--bench-profile` the row then takes the profile of
    that callee, which runs once more after the timing and carries the device counters."""
    case = item.stash.get(CASE, None)
    status = "timed" if case is None or not case.data.checked else "loose" if case.data.loose else "correct"
    if (refusal := _misplaced(item, case)) is not None:
        return _row(item, "failed", refusal)
    if case is None or (callee := _callee(item, case)) is None:
        return _row(item, status)
    if (watch := item.stash.get(WATCH, None)) is not None:
        watch.stop()  # its thread reads the device every millisecond, which no timed series may run beside
    protocol = item.config.stash[PROTOCOL]
    harness = Harness.of(protocol, callee)
    measurement = protocol.measure(callee)
    stats = measurement.host
    work = case.data.work
    row = replace(
        _row(item, status),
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
        warm_ns=measurement.warm_ns,
    )
    row = _with_steady(row, measurement)
    if not item.config.getoption("bench_profile"):
        return row
    return replace(row, **asdict(_profile(item, case, callee)))


def _profile(item: pytest.Item, case: Case, callee: Callee[None]) -> ProfileFields:
    """The profile of the call the protocol timed, run once more inside one native window. A host with no window for the
    call, or a window that fails to open (mainboard raises ValueError when a tracer has no collector), names its reason
    in the row instead."""
    try:
        window = case.host.profile(_language(item), callee, _artifact(item))
    except (RuntimeError, ValueError) as error:
        return ProfileFields.unavailable(error)
    return ProfileFields.of(window, case.data.work)


def _artifact(item: pytest.Item) -> Path | None:
    """The file a profile is saved to: `<result stem>.profiles/<example>-<language>-<size>.json` beside the session's
    result file, or None when the session names no result file."""
    if (result := _result(item.config)) is None:
        return None
    name = f"{item.path.parent.name}-{_language(item)}-{item.stash[SIZE]}.json"
    return result.with_name(f"{result.stem}.profiles") / name


def _keep(config: pytest.Config) -> None:
    """Write the rows so far to the session's file, atomically, so a session killed before its end keeps the items it
    finished; the session's end writes them again with the scaling summaries."""
    if (target := _result(config)) is None:
        return
    partial = target.with_name(target.name + ".partial")
    write_json(config.stash[RECORDER].rows, partial)
    partial.replace(target)


def _result(config: pytest.Config) -> Path | None:
    """The file this session writes its rows to, named once for the session, or None when `--bench-json` names none."""
    if (named := config.getoption("bench_json")) is None:
        return None
    if (target := config.stash.get(RESULT, None)) is None:
        target = config.stash[RESULT] = _result_path(named, config.stash.get(MACHINE, UNKNOWN_MACHINE))
    return target


def _verdict(item: pytest.Item, call: pytest.CallInfo[None]) -> Row:
    """The row of a setup or call: the measured row of a passed call, else the status that the exception it raised
    names. An overrun in any phase is `timeout`."""
    if call.excinfo is None:
        return item.stash[ROW]
    exc = call.excinfo.value
    match exc:
        case Overrun():
            return _row(item, "timeout", exc.reason)
        case NamedRefusal():
            return _row(item, "unsupported", _error_text(exc))
        case pytest.skip.Exception() if isinstance(item, Refused):
            return _row(item, "unsupported", _error_text(exc))
        case pytest.skip.Exception():
            return _row(item, "skipped", _error_text(exc))
        case _:
            return _row(item, "failed", _error_text(exc))


def _overrun(call: pytest.CallInfo[None]) -> Overrun | None:
    """The overrun that ended a phase, or None when the phase ended any other way."""
    if call.excinfo is not None and isinstance(exc := call.excinfo.value, Overrun):
        return exc
    return None


def _language(item: pytest.Item) -> str:
    """The language an item times: the one collection gave it, else its file's, as a refused item's is."""
    return item.stash.get(LANGUAGE, None) or languages.language_of(item.path)


def _bound(item: pytest.Item, phase: str) -> AbstractContextManager[None]:
    """The timeout of a benchmark item as the bound on its setup or teardown.

    Those make and free the inputs; an item with no timeout gets nothing."""
    return _bounded(item, item.stash[TIMEOUT], phase) if TIMEOUT in item.stash else nullcontext()


def _callee(item: pytest.Item, case: Case) -> Callee | None:
    """The callee the protocol times: the run's own, else the host's clock around the call the body benched."""
    if case.run is not None:
        return case.run.callee
    if case.bench.timed is None:
        return None
    return case.host.callee(_language(item), case.bench.timed)


def _misplaced(item: pytest.Item, case: Case | None) -> str | None:
    """Why a run is refused when its framework or driver says it ran on a device its language does not expect here: a
    silent CPU fallback is a failed row, not a slow one. A placement that no probe can read is no refusal."""
    machine = item.config.stash.get(MACHINE, UNKNOWN_MACHINE)
    placed = _placed(case, machine)
    if placed.ran_on is RanOn.UNKNOWN:
        return None
    expected = Common.load(item.path.parent).expected(_language(item), machine.vendor)
    if placed.ran_on == expected:
        return None
    return f"ran on {placed.ran_on}, expected {expected}"


def _placed(case: Case | None, machine: Machine) -> Placement:
    """Where the measured call of `case` ran: the placement its foreign driver reported, else the probe's read of a
    Python call, named by the machine's device of that kind."""
    if case is None:
        return UNPLACED
    if case.run is not None:
        return case.run.placement
    return Placement(device=machine.device(case.bench.ran_on), ran_on=case.bench.ran_on)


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
    is_folder = target.is_dir() or value.endswith(os.sep) or target.suffix != ".json"
    if not is_folder and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        return target
    folder = target if is_folder else target.parent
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
