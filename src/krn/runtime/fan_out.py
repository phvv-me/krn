"""How a CPU launch runs the chunks of its grid at once on the host's cores.

A chunk entry takes a launch's frame and a chunk's index (`krn._internals.il.llvm.module.CHUNK`). Each call allocates
its own block-shared arrays, so no two chunks share one, and a fan-out returns once every chunk has run."""

import ctypes
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import cache

from .._internals import jit
from ..compiler.plan import CPU_WORKERS

ENTRY = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int64)
OPENMP = "libgomp.so.1"
PATIENCE = 256
TEAM = """define void @krn.team(ptr %claims) {
entry:
  %fn = load ptr, ptr %claims, align 8
  %frame.at = getelementptr i8, ptr %claims, i64 8
  %frame = load ptr, ptr %frame.at, align 8
  %chunks.at = getelementptr i8, ptr %claims, i64 16
  %chunks = load i64, ptr %chunks.at, align 8
  %next = getelementptr i8, ptr %claims, i64 24
  br label %claim
claim:
  %i = atomicrmw add ptr %next, i64 1 monotonic
  %more = icmp ult i64 %i, %chunks
  br i1 %more, label %run, label %done
run:
  call void %fn(ptr %frame, i64 %i)
  br label %claim
done:
  ret void
}
"""


class FanOut(ABC):
    """A way to run `chunks` calls of the chunk entry at address `entry` on the frame at `frame`.

    `least` is the fewest chunks of counted work it pays for: a launch of fewer runs as one chunk on its caller."""

    least = 2

    @abstractmethod
    def __call__(self, entry: int, frame: int, chunks: int) -> None: ...


class Dispatched(FanOut):
    """libdispatch's `dispatch_apply_f`, on its pool of the host's cores and the calling thread.

    No Python runs between the chunks."""

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        self._apply(chunks, None, frame, entry)

    def __init__(self, apply: Callable[[int, None, int, int], None]) -> None:
        self._apply = apply


class Pooled(FanOut):
    """A pool of Python threads, for a host with neither libdispatch nor libgomp.

    Each chunk is one submitted call, which the calling thread waits on."""

    @staticmethod
    def _drain(futures: list[Future[None]]) -> None:
        """Cancel the chunks not started and wait out the running ones, even through Ctrl-C.

        A running chunk writes the frame a later launch reuses, so an interrupt is raised again once none runs."""
        for future in futures:
            future.cancel()
        try:
            wait(futures)
        except KeyboardInterrupt:
            Pooled._drain(futures)
            raise

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        futures: list[Future[None]] = []
        try:
            self._submit(futures, ENTRY(entry), frame, chunks)
        finally:
            self._drain(futures)

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=CPU_WORKERS, thread_name_prefix="krn-cpu")

    def _submit(self, futures: list[Future[None]], call: Callable[[int, int], None], frame: int, chunks: int) -> None:
        """Submit every chunk into `futures`, then wait for them all."""
        futures.extend(self._pool.submit(call, frame, index) for index in range(chunks))
        wait(futures)


class Spell(threading.local):
    """The width of one calling thread's team, since libgomp keeps a pool of threads for each thread that calls it.

    It grows to a wider launch at once and narrows only after `PATIENCE` launches in a row that all asked for less, to
    the widest of them."""

    narrow = peak = width = 0

    def team(self, asked: int) -> int:
        """The threads of the team a launch that could use `asked` of them runs on."""
        self.peak, self.narrow = max(self.peak, asked), self.narrow + 1
        if asked >= self.width or self.narrow == PATIENCE:
            self.width, self.peak, self.narrow = self.peak, 0, 0
        return self.width


class Teamed(FanOut):
    """libgomp's `GOMP_parallel`, which runs `TEAM` on a team of the calling thread and other cores.

    Each member claims chunks from one counter until none is left, and one that finds none returns at once. libgomp
    ends the pool threads a smaller team leaves out and starts them again for the next larger one, about 40 us a
    thread, so two launches of different widths in turn paid for those threads at every launch (2,272 us a pair on 72
    cores). A team of every core never does, and costs a launch of 4 chunks 20.3 us there where a team of 4 costs 7.7.
    So the team is as wide as the widest launch of a spell (`Spell`): launches of different widths in turn share the
    wider team, and a run of narrow ones pays for the wide team `PATIENCE` times, about what the threads it would
    start again cost. A launch needs `least` chunks to pay for a team at all."""

    least = 4

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        claims = (ctypes.c_uint64 * 4)(entry, frame, chunks, 0)
        self._parallel(self._team, ctypes.addressof(claims), self._spell.team(min(chunks, CPU_WORKERS)), 0)

    def __init__(self, parallel: Callable[[int, int, int, int], None]) -> None:
        layout = jit.host()
        text = f'target datalayout = "{layout.datalayout}"\ntarget triple = "{layout.triple}"\n{TEAM}'
        self._parallel, self._engine = parallel, jit.compile(text, "krn.team", 1, jit.OPTIMIZATION)
        self._team, self._spell = self._engine.get_function_address("krn.team"), Spell()


@cache
def fan_out() -> FanOut:
    """The host's fastest fan-out: libdispatch's (macOS), else libgomp's (Linux), else Python threads."""
    try:
        apply = ctypes.CDLL(None).dispatch_apply_f
    except AttributeError:
        try:
            parallel = ctypes.CDLL(OPENMP).GOMP_parallel
        except OSError:
            return Pooled()
        parallel.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint)
        parallel.restype = None
        return Teamed(parallel)
    apply.argtypes = (ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    apply.restype = None
    return Dispatched(apply)
