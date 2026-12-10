"""The harness configuration a row was timed under, which two rows must share to be compared. A row's language,
version and callable differ by nature; everything else that shapes its samples (the protocol's thresholds, what the
flush before each sample does, any guard that waits or reads the device beside the calls, and kbench's own code) is
here, and its digest goes into every row, so a comparison of rows timed differently is refused rather than made. A
guard that ran for one language only once halved that language's apparent speed unnoticed; the digest makes such a
difference a refusal.
"""

import hashlib
import inspect
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import ClassVar

from ._values import value
from .callee import Rotation
from .capacity import CPUAllocation
from .protocol import Flush, Protocol


@value
class Harness:
    """What timed a row besides the version itself.

    protocol: the thresholds and caps of the run.
    sets: the input sets whose calls the series took in turn (`kbench.callee.Rotation`); a set's call comes back to warm
    caches only after the others ran, so rows timed over different counts are not compared.
    cpu_allocation: the affinity, quota and usable CPU count for a measured CPU call, when known.
    flush, flush_bytes: what the flush before each sample did, and over how many bytes; None for a child process,
    which flushes on its own.
    guard: the class of the guard that waits or reads the device between samples, None for none.
    kbench: the digest of kbench's own source, which holds the protocol, the timers, the callees and the clock each
    language is waited on by.
    timer, synchronize: the timer's class and the call that waits for a language's work, None for a child process.
    code: the digest of the source of the rotation's, its callees' and the timer's classes and their bases, a host's
    own included.

    The last three differ by language by design, krn's timer subclassing kbench's and each runtime waiting on its own
    queue, so they are recorded and left out of the digest; the A/A comparison checks that they do not bias a
    comparison, and a version whose `code` changes within a campaign is refused."""

    AUDIT: ClassVar[tuple[str, ...]] = ("code", "synchronize", "timer")

    protocol: Protocol
    sets: int
    flush: Flush
    flush_bytes: int | None
    guard: str | None
    kbench: str
    timer: str | None
    synchronize: str | None
    code: str
    cpu_allocation: CPUAllocation | None = None

    @classmethod
    def of(cls, protocol: Protocol, callee: Rotation, *, cpu_allocation: CPUAllocation | None = None) -> Harness:
        """The harness that `protocol` times `callee` under, in this process."""
        clock = callee.clock
        kinds = (type(callee), *(type(each) for each in callee.callees), *(() if clock is None else (type(clock[0]),)))
        return cls(
            protocol=protocol,
            sets=len(callee.callees),
            cpu_allocation=cpu_allocation,
            flush=callee.flush_kind,
            flush_bytes=callee.flush_bytes,
            guard=callee.guard_name,
            kbench=source_digest(),
            timer=None if clock is None else _name(type(clock[0])),
            synchronize=None if clock is None else _name(clock[1]),
            code=Harness._code(*kinds),
        )

    @staticmethod
    def _code(*kinds: type) -> str:
        """The sha256 of the source of `kinds` and every base they inherit, each class once.

        A class without readable source, a builtin, adds its name and a mark that its source was not read."""
        digest = hashlib.sha256()
        for base in dict.fromkeys(base for kind in kinds for base in kind.__mro__):
            digest.update(_name(base).encode())
            try:
                digest.update(inspect.getsource(base).encode())
            except TypeError, OSError:
                digest.update(b"<no source>")
        return digest.hexdigest()

    def digest(self) -> str:
        """The sha256 two comparable rows share, over every field but the per-language `AUDIT` ones."""
        shared = {key: field for key, field in asdict(self).items() if key not in self.AUDIT}
        return hashlib.sha256(json.dumps(shared, sort_keys=True, default=str).encode()).hexdigest()


def _name(thing: type | Callable[[], None]) -> str:
    return f"{thing.__module__}.{getattr(thing, '__qualname__', type(thing).__qualname__)}"


@cache
def source_digest() -> str:
    """The sha256 of the kbench modules that shape a sample, file by file, computed once a process.

    Reports and the rows' other fields change without changing a timing, so they are left out."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in TIMING_SOURCES:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


# the modules a sample's timing runs through: the protocol, the callees, the timers, the hosts, the clock of each
# language, the child processes and the drivers that time inside them, and the plugin that drives them
TIMING_SOURCES = (
    "callee.py",
    "child.py",
    "derive.py",
    "drivers/child.jl",
    "drivers/driver.jl",
    "drivers/driver.mojo",
    "foreign.py",
    "host.py",
    "host_julia.py",
    "host_mojo.py",
    "languages.py",
    "plugin.py",
    "protocol.py",
    "tensors.py",
    "timers/cpu.py",
    "timers/cuda.py",
    "timers/metal.py",
    "timers/timer.py",
)
