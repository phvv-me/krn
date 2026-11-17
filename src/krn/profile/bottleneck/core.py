# One-call bottleneck profiling and GPU-contention gating.

from typing import TYPE_CHECKING

from ..enums import Activity
from ..profiler import Profiler
from ..spans import span
from .report import ProfileReport

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...hw.devices.base import Adapter


def profile[T, S](
    fn: Callable[[], T],
    *,
    gpu: Adapter | None = None,
    iters: int = 1,
    warmup: int = 0,
    sync: Callable[[], S] | None = None,
    kinds: Activity | None = None,
) -> ProfileReport:
    """Run zero-arg `fn` `iters` times in one traced pass, after `warmup` untimed runs.

    gpu: overrides the session's own device discovery. Bandwidth is scored against whichever
        device the session settled on, so a report never loses its peak for want of this.
    sync: a device barrier after each run (e.g. `torch.cuda.synchronize`) so async GPU work
        is captured rather than just the launch.
    kinds: None asks for the device activity the host's native collector gathers; a host without one reports it
        unavailable with its reason and still times the spans. Explicit kinds the host lacks raise TargetError, and
        so does a missing vendor extra, since foreign library kernels (Torch, CuPy) must not be timed silently.
    """
    session = _run(fn, iters=iters, warmup=warmup, sync=sync, kinds=kinds, gpu=gpu)
    scored = session.sampler.gpu
    return ProfileReport.from_profile(
        session.result(),
        iterations=iters,
        peak_bandwidth_gbps=scored.peak.memory_bandwidth_gbs if scored is not None else None,
    )


def _run[T, S](
    fn: Callable[[], T],
    *,
    iters: int,
    warmup: int,
    sync: Callable[[], S] | None,
    kinds: Activity | None,
    gpu: Adapter | None,
) -> Profiler:
    """The finished session rather than its result, since the caller also reads its device."""
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    # No kinds named is the default: the profiler asks for what the host collects and reports it unavailable where the
    # host collects nothing. Named kinds are a request, so the profiler refuses the ones the host lacks.
    deep = Profiler.Feature.ACTIVITY if kinds else Profiler.Feature(0)
    named = Profiler.Feature.SPANS | Profiler.Feature.DEVICE | deep
    with Profiler(
        gpus=(gpu,) if gpu is not None else (),
        features=None if kinds is None else named,
        activities=kinds,
    ) as profiler:
        for _ in range(iters):
            with span("fn"):
                fn()
            if sync is not None:
                sync()
    return profiler


def gpu_busy(
    gpu: Adapter | None,
    *,
    util_threshold: int = 10,
    memory_threshold_pct: float = 90.0,
) -> bool:
    """Whether `gpu` is under load, its compute or memory percent over the threshold.

    A CPU-only host (None) always reads as idle.
    """
    if gpu is None:
        return False
    reading = gpu.snapshot()
    used, total = reading.memory_used_bytes, reading.memory_total_bytes
    memory_busy = used is not None and total is not None and total > 0 and 100 * used / total > memory_threshold_pct
    return (reading.utilization_percent or 0) > util_threshold or memory_busy
