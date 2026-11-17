"""Three real failures, rendered by Rich the way an application shows them

krn installs no handler, so the application decides how errors look. Each failure below is raised for real, and a
recording Rich console renders its traceback: an invalid setting, a cluster barrier the RTX 4090 target sm_89 and the
Apple M4 target apple_m4 both lack, and a kernel construct the capture refuses. Each traceback names the application
frame, the failing expression, the target and a remedy, and none prints a tensor. Nothing is launched on a device: the
setting is refused by its own check, and the kernels are captured for sm_89 and apple_m4, which the card does not stand
in for.

Milestone: 4
Topics: diagnostics, Rich, SettingError, TargetError, CaptureError
Needs: 300_diagnostics_render_a_useful_failure
"""

import io
import logging
import re

import numpy as np
from rich.console import Console
from rich.traceback import Traceback

import krn
from krn import Vector, cluster, grid, kernel, targets
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError, SettingError, TargetError

log = logging.getLogger("315_diagnostics_render_errors_with_rich")
RTX_4090 = targets.Target.of("sm_89")


@kernel
def barrier_clusters(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    """Each block of a cluster waits at the cluster barrier: an instruction the sm_89 target does not have."""
    i = grid.thread_rank()
    cluster.sync()
    out[i] = x[i]


@kernel
def set_literal(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    """A set literal has no kernel form: the capture refuses it at its own line."""
    xs = {x[0], x[1]}
    out[0] = len(xs)


SET_REFUSAL = re.compile(r":\s*\d+\s*:\s*\d+\s*: error: a set has no fixed layout")  # the console may wrap the path


def render(error: BaseException) -> str:
    """The traceback Rich prints for `error`, as plain text, with the application frame and no locals."""
    console = Console(file=io.StringIO(), record=True, width=100, color_system=None)
    traceback = Traceback.from_exception(
        type(error), error, error.__traceback__, show_locals=False, suppress=[krn], width=100
    )
    console.print(traceback)
    return console.export_text()


def _flat(text: str) -> str:
    """The text with each run of whitespace as one space, so the console's line wrapping cannot split a match."""
    return " ".join(text.split())


def main() -> None:
    try:
        krn.configure(**{"run.graphs": "maybe"})
    except SettingError as error:
        setting = render(error)
    else:
        raise AssertionError("run.graphs='maybe' was accepted")
    assert all(part in _flat(setting) for part in ("run.graphs", "'maybe'", "expected a boolean")), setting
    log.info("[inspect] setting refused before anything runs:\n%s", setting)

    x, out = np.zeros(8, dtype=np.float32), np.zeros(8, dtype=np.float32)
    try:
        capture(barrier_clusters, x, out, target=RTX_4090)
    except TargetError as error:
        barrier = render(error)
    else:
        raise AssertionError("cluster.sync was captured for sm_89")
    assert all(part in _flat(barrier) for part in ("cluster.sync", "sm_89", "Instead:")), barrier
    log.info("[capture] target refused cluster.sync:\n%s", barrier)

    try:
        capture(barrier_clusters, x, out, target=targets.Target.of("apple_m4"))
    except TargetError as error:
        apple_barrier = render(error)
    else:
        raise AssertionError("cluster.sync was captured for apple_m4")
    assert all(part in _flat(apple_barrier) for part in ("cluster.sync", "apple_m4", "Instead:")), apple_barrier
    log.info("[capture] apple_m4 refused cluster.sync:\n%s", apple_barrier)

    try:
        capture(set_literal, x, out, target=RTX_4090)
    except CaptureError as error:
        literal = render(error)
    else:
        raise AssertionError("a set literal was captured")
    assert SET_REFUSAL.search(_flat(literal)), literal
    assert "xs = {x[0], x[1]}" in _flat(literal) and "^" in literal, literal
    log.info("[capture] capture refused a set literal:\n%s", literal)

    assert all(
        text.count("\n") < 150 and "array(" not in text and "CPUTensor(" not in text
        for text in (setting, barrier, apple_barrier, literal)
    )  # lines, not characters: the box pads every line to the longest path, so characters grow with the checkout path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
