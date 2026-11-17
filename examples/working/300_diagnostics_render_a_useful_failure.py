"""Failures a caller can read: a missing target feature and a refused launch, rendered plainly

The kernel waits at a cluster barrier with `cluster.sync`, which the RTX 4090 target sm_89 and the Apple M4 target
apple_m4 both lack: thread block clusters need Hopper or a newer NVIDIA target. Capture refuses it before any backend
runs, with a `TargetError` that names the feature, the target, the reason and the targets that have it. The same kernel
captures for sm_120a, and the shuffle kernel `swap_partner` captures for sm_89 and runs on the device here, so the
refusal belongs to the target and not to the kernel. The three renderings never replace the exception: the object caught
is the object rendered. A launch with the wrong dtype or rank is refused on the host before any device work, and the
refusal names the argument and maps to the caller's line.

Milestone: 0
Topics: errors, TargetError, capture, rich, launch validation
Needs: 000_baseline_hash_integers_on_a_device
"""

import io
import logging
import traceback
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.traceback import Traceback

import krn
from krn import Blocks, Vector, cluster, grid, host, items, kernel, targets, warp
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError

log = logging.getLogger("300_diagnostics_render_a_useful_failure")
THIS = Path(__file__).resolve()
RTX_4090 = targets.Target.of("sm_89")
FACTS = ("cluster.sync", "sm_89", "CLUSTERS", "sm_120a")


@kernel
def swap_partner(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_xor(x[i], 1)  # every lane of the warp takes part in the shuffle


@kernel
def barrier_clusters(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    cluster.sync()  # every block of the cluster waits here
    out[i] = x[i]


@kernel
def scale(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * 2.0


def refusal(kernel_fn: krn.Kernel, target: targets.Target) -> TargetError:
    """The `TargetError` that capturing `kernel_fn` for `target` raises."""
    try:
        capture(kernel_fn, target=target)
    except TargetError as error:
        return error
    else:
        raise AssertionError("expected TargetError")


def render_rich(error: TargetError) -> str:
    """The traceback of `error` as Rich prints it, into a buffer rather than a global handler."""
    buffer = io.StringIO()
    Console(file=buffer, width=100, color_system=None).print(
        Traceback.from_exception(type(error), error, error.__traceback__)
    )
    return buffer.getvalue()


def report(title: str, text: str) -> None:
    log.info("[capture] %s", title)
    for line in text.rstrip().splitlines():
        log.info("[capture] %s", line)


def where(error: BaseException) -> str:
    """The frame of this file the error passed through: file, line and the statement."""
    frame = [f for f in traceback.extract_tb(error.__traceback__) if Path(f.filename) == THIS][-1]
    return f"{THIS.name}:{frame.lineno}  {frame.line}"


def invalid_launch(device: host.Device, level: str) -> None:
    x = krn.tensor(np.array([1, 2], dtype=np.float32), device=device)
    out = krn.empty(2, dtype=T.f32, device=device)
    wrong_dtype = krn.zeros(2, dtype=T.f64, device=device)
    matrix = krn.zeros((2, 2), dtype=T.f32, device=device)
    cases = (
        ("dtype", x, wrong_dtype, "`out`"),
        ("rank", matrix, out, "`x`"),
    )
    for name, first, second, fragment in cases:
        try:
            scale[device](first, second)
        except TypeError as error:
            assert fragment in str(error), str(error)
            assert where(error).endswith("scale[device](first, second)"), where(error)
            log.info("%s %s refused before any device work: %s; at %s", level, name, error, where(error))
        else:
            raise AssertionError(f"expected TypeError for the {name} launch")


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    invalid_launch(device, level)

    error = refusal(barrier_clusters, RTX_4090)
    renderings = {
        "str(error)": str(error),
        "traceback.format_exception(error)": "".join(traceback.format_exception(error)),
        "rich Traceback": render_rich(error),
    }
    for title, text in renderings.items():
        report(title, text)
        normalized = " ".join(text.split())
        for fact in FACTS:
            assert fact in normalized, f"{title} lacks {fact!r}"
    assert error.__traceback__ is not None
    assert error.feature == "cluster.sync" and error.target == "sm_89"
    apple = refusal(barrier_clusters, targets.Target.of("apple_m4"))
    assert apple.feature == "cluster.sync" and apple.target == "apple_m4", apple
    assert "CLUSTERS" in str(apple), str(apple)
    log.info("[capture] apple_m4 refuses the same barrier: %s", str(apple).splitlines()[0])

    capture(barrier_clusters, target=targets.Target.of("sm_120a"))
    log.info("[capture] sm_120a captures the same kernel: the refusal belongs to the target, not to the kernel")
    capture(swap_partner, target=RTX_4090)
    log.info("[capture] sm_89 captures the shuffle kernel: a warp shuffle is a feature sm_89 has")

    x = np.arange(320, dtype=np.float32)
    out = np.zeros_like(x)
    swap_partner[device](x, out, launch=Blocks(10, threads=32))
    if (
        device.target.warp_size == 1
    ):  # a one-lane CPU warp has no lane 1, so the partner is out of the warp: each keeps its own
        np.testing.assert_array_equal(out, x)
        log.info("%s a one-lane warp has no partner: shfl_xor returns each lane's own value", level)
    else:
        np.testing.assert_array_equal(out, (np.arange(320) ^ 1).astype(np.float32))
        log.info("%s the card has warp.shfl_xor: every lane holds its partner's value, lane 0 holds 1", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
