"""Opt-in observations of device branches within a scheduled launch."""

from time import perf_counter_ns

import numpy as np

from .. import Blocks, Kernel, Tensor, tracing
from ..runtime.factories import tensor


def guarded[*Args](
    fn: Kernel,
    *args: *Args,
    launch: Blocks,
    out: Tensor,
    fallback: str,
    groups: int = 1,
    lanes: bool = False,
    on_pass: tuple[str, ...] = (),
    on_fallback: tuple[str, ...] = (),
) -> None:
    """Read live choices separately from the immutable schedule."""
    if not tracing.active() or not tracing.observing_branches():
        fn(*args, launch=launch)
        return
    if lanes:
        if groups != 1 or not launch.threads or launch.threads % 32 or out.device.target.warp_size != 32:
            raise ValueError("Lane observations require whole 32-lane warps")
        groups = launch.threads
    size = launch.x * launch.y * launch.z * groups
    names = on_pass + on_fallback
    rows = 1 + len(names)
    shape = (2 * rows, size // 32) if lanes else (rows, size)
    marks = tensor(np.zeros(shape, dtype=np.uint32), device=out.device)
    start = perf_counter_ns()
    fn(*args, launch=launch, marks=marks, observe=True)
    values = marks.numpy()
    if lanes:
        bits = np.unpackbits(values.view(np.uint8), axis=1, bitorder="little")
        values = bits[::2] + 2 * bits[1::2]
    data, *details = values
    if not np.all((data == 1) | (data == 2)):
        raise RuntimeError(f"{fn.name} left missing or invalid branch observations")
    flags = data == 2
    checks = []
    for name, values in zip(names, details, strict=True):
        fallback_only = name in on_fallback
        required = flags == fallback_only
        if not np.all(np.where(required, (values == 1) | (values == 2), values == 0)):
            raise RuntimeError(f"{fn.name} left missing or unexpected observations for {name}")
        checks.append(
            tracing.BranchCheck(name=name, on_fallback=fallback_only, outcomes=values.astype(np.uint8).tobytes())
        )
    branch = tracing.Branch(fallback=fallback, groups_per_block=groups, flags=flags.tobytes(), checks=tuple(checks))
    tracing.finish(start, "branch", fn.name, out.device.target.arch, branch=branch)
