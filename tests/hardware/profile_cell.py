"""One leaderboard cell of a krn version on a device: the version's call at a size class and type, made and checked
once as kbench makes it, then `krn.profile.profile_call` over its warm calls (steady time, kernels with their device
time, host time by module), and the bodies its `General`s chose (INFO log).

argv: the version file (`tests/bench/<folder>/_krn.py`), the size class (`kb`, `set:queries=10000,keys=10000`), the
type (`-` for the folder's own), the device kind, the calls a batch, then the problem for a folder of several. Run
from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.`. With `KEEP=<folder>` in the environment the first
call keeps each kernel's IL after every pass, its IR and its source, and its PTX on NVIDIA, in that folder, and with
`SASS=1` its SASS too, which needs an nvdisasm that answers (the toolkit's bin on PATH). Before the
profile it logs what the system did for a call (CPU time over every thread, page faults, switches, tasks born), and
`FAN_OUT=whole` or `FAN_OUT=serial` replaces the CPU's fan-out first (`team_sizes.use`), to tell what a kernel's
chunks cost from what running them at once costs. `LINES=<n>` lists that many host functions instead of 12, and
`CALLERS=<names>` (function names joined by commas) then runs the calls under cProfile and logs who called each.
`BEFORE=<types>` (joined by commas) first makes and checks the cell in each of those types and drops it, as a kbench
session runs a folder's types in one process on one loaded version, so the profiled cell meets the kernels they left.
`BEFORE_CALLS=<n>` calls each of them that many times, as a session times it, `BEFORE_KEPT=1` keeps their tensors alive
through the profile, and `INSIDE=1` profiles inside `with device:`, where a version's `check` times its call."""

import cProfile
import importlib.util
import io
import logging
import os
import pstats
import resource
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType

from kbench.common import Common
from kbench.data import Data
from team_sizes import use

import krn
from krn.profile import profile_call
from krn.runtime.settings import configure

log = logging.getLogger("cell")
STAT = Path("/proc/stat")


class Cell:
    """A version's call at a size class and type on a device kind, made and checked once as kbench makes it.

    It is the `bench` its version's `check` takes: it runs the call once and keeps it as `call`.

    version, size, kind, place: the version file, the size class, the type (`-` for the folder's own) and the device
        kind.
    problem: the problem of a folder of several.
    """

    call: Callable[[], None]

    @staticmethod
    def _module(version: str) -> ModuleType:
        """The version file loaded once as the module `version`, which a kernel of the version reads."""
        if (loaded := sys.modules.get("version")) is not None and loaded.__file__ == version:
            return loaded
        spec = importlib.util.spec_from_file_location("version", version)
        module = sys.modules["version"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def __call__[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]:
        def proxy(*args: P.args, **kwargs: P.kwargs) -> R:
            self.call = lambda: fn(*args, **kwargs)
            return fn(*args, **kwargs)

        return proxy

    def __init__(self, version: str, size: str, kind: str, place: str, problem: str | None = None) -> None:
        common = Common.load(Path(version).parent, problem)
        data = Data(common, size, None if kind == "-" else kind)
        self.device = next(each for each in krn.devices() if each.kind == place)
        self.label = f"{common.name} {size} {kind} {self.device.target.arch}"
        native = ("ptx", *(("sass",) if os.environ.get("SASS") else ())) if self.device.target.vendor == "nv" else ()
        artifacts = ("ir", "steps", "source", *native)
        folder = os.environ.get("KEEP")
        with configure(**{"debug.keep": artifacts, "debug.dump_dir": folder}) if folder else nullcontext():
            self._module(version).check(data, self, self.device)
        log.info("checked: largest error %s, %s ulp", data.last_error, data.last_ulp)


def born() -> int:
    """The tasks (processes and threads) the whole host has started since boot, 0 where the system does not count."""
    try:
        return next(int(line.split()[1]) for line in STAT.read_text().splitlines() if line.startswith("processes"))
    except FileNotFoundError:
        return 0


def system_work(cell: Cell, calls: int) -> str:
    """What the system did for a call over a batch of `calls`, read from this process's own counters.

    The wall time, the CPU time of every thread, the minor page faults, the voluntary context switches, and the tasks
    born on the host meanwhile."""
    cell.device.sync()
    before, tasks, began = resource.getrusage(resource.RUSAGE_SELF), born(), time.perf_counter()
    for _ in range(calls):
        cell.call()
    cell.device.sync()
    wall, after = time.perf_counter() - began, resource.getrusage(resource.RUSAGE_SELF)
    each = 1e6 / calls
    return (
        f"a call of {calls}: {wall * each:.1f} us wall, {(after.ru_utime - before.ru_utime) * each:.1f} us user and "
        f"{(after.ru_stime - before.ru_stime) * each:.1f} us system over every thread, "
        f"{(after.ru_minflt - before.ru_minflt) / calls:.2f} minor faults, "
        f"{(after.ru_nvcsw - before.ru_nvcsw) / calls:.2f} voluntary switches, "
        f"{(born() - tasks) / calls:.2f} tasks born"
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    version, size, kind, place, calls, *problem = sys.argv[1:]
    earlier = [Cell(version, size, each, place, *problem) for each in os.environ.get("BEFORE", "").split(",") if each]
    for each in earlier:
        for _ in range(int(os.environ.get("BEFORE_CALLS", "0"))):
            each.call()
    if "BEFORE_KEPT" not in os.environ:
        earlier.clear()
    cell = Cell(version, size, kind, place, *problem)
    if way := os.environ.get("FAN_OUT"):
        use(way)
        cell.call()
    with cell.device if "INSIDE" in os.environ else nullcontext():
        log.info("fan-out %s, %s", os.environ.get("FAN_OUT", "as built"), system_work(cell, int(calls)))
        report = profile_call(cell.call, device=cell.device, label=cell.label, calls=int(calls))
        log.info("\n".join(report.lines(int(os.environ.get("LINES", "12")))))
        if names := os.environ.get("CALLERS"):
            log.info("%s", callers(cell, int(calls), names.split(",")))


def callers(cell: Cell, calls: int, names: list[str]) -> str:
    """Who called each of the functions `names` over `calls` calls, as cProfile counts them (times are the profiler's,
    several times a plain call's)."""
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(calls):
        cell.call()
    cell.device.sync()
    profiler.disable()
    text = io.StringIO()
    stats = pstats.Stats(profiler, stream=text).sort_stats("tottime")
    for name in names:
        stats.print_callers(rf"\({name}\)")
    return text.getvalue()


if __name__ == "__main__":
    main()
