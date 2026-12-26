"""Run a sanitizer on a real launch: it finds the read past the end of a tensor the device does not check

The device does not check array indices, so a read past the end of a tensor returns whatever memory lies there, and no
Python exception names the line. compute-sanitizer's memcheck does check, and on an Apple GPU Metal's shader validation
layer does the same. Each launch runs as a child process under the tool, with a timeout, and the report is read back and
counted, so nothing here is only printed. The clean launch must exit 0, print its three values and report no errors. The
launch that reads elements 3 to 5 of its three-element input (shift 3) must report at least one invalid read. On NVIDIA
the device then fails that launch with a sticky error, so the child exits non-zero and its report says why; on an Apple
GPU the validation layer zero-fills the read, so the child exits 0 and the report alone names the read. Memcheck reports
a read in the gap between tensors, which catches this overrun. An overrun that lands inside a neighbouring live tensor
is invisible with any allocator, so memcheck cannot name it. Nor does it check the host's own memory, which some devices
read in place, so the input is a tensor of the device here. The barrier check that synccheck would make is planned in
925, since krn refuses the divergent barrier before the device sees it.

Milestone: 5
Topics: native debuggers, sanitizers, memcheck, device index errors
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging
import sys
from pathlib import Path

import numpy as np

import krn
from krn import Items, grid, host, kernel
from krn import types as T
from krn.debug import ComputeSanitizer, Sanitizer, SanitizerTool, ShaderValidation
from krn.errors import KernelErrorGroup

log = logging.getLogger("920_debugging_run_compute_sanitizer_on_a_launch")
CLEAN, OVERRUN = 0, 3


@kernel
def read_shifted(x: T.vf32, out: T.vf32, shift: T.u64) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = x[i + shift]


def launch(shift: int) -> np.ndarray:
    out = np.zeros(3, np.float32)
    read_shifted(krn.tensor(np.arange(1, 4, dtype=np.float32)), out, shift, launch=Items(3))
    return out


def checked_by_the_cpu(device: host.Device, level: str) -> None:
    """A CPU checks each index itself: the clean launch prints its values, and the overrun is refused by name at the
    launch. No external sanitizer runs on the CPU."""
    clean = launch(CLEAN)
    device.sync()
    assert clean.tolist() == [1.0, 2.0, 3.0], clean.tolist()
    log.info("%s clean launch: values %s", level, clean.tolist())
    try:
        launch(OVERRUN)
        device.sync()
    except KernelErrorGroup as group:
        assert all(isinstance(error, IndexError) and "of `x` with extent 3" in str(error) for error in group.exceptions)
        log.info(
            "%s the read past the end is refused by name, %d reads: %s",
            level,
            len(group.exceptions),
            group.exceptions[0],
        )
    else:
        raise AssertionError("the CPU read past the end of x")


def main() -> None:
    if sys.argv[1:2] == ["--child"]:
        log.info("child values %s", launch(int(sys.argv[2])).tolist())
        return

    device = krn.device()
    level = f"[device {device.target.arch}]"
    if device.target.vendor == "cpu":
        checked_by_the_cpu(device, level)
        return
    tool: SanitizerTool = (
        ShaderValidation() if krn.device().target.vendor == "apple" else ComputeSanitizer(Sanitizer.MEMCHECK)
    )
    clean = tool.run(Path(__file__), "--child", str(CLEAN))
    assert clean.exit_code == 0, clean.text
    assert "child values [1.0, 2.0, 3.0]" in clean.text, clean.text
    assert clean.errors == 0, f"the clean launch reported {clean.errors} errors"
    log.info("%s sanitizer on the clean launch: exit 0, values [1.0, 2.0, 3.0], %d errors", level, clean.errors)

    overrun = tool.run(Path(__file__), "--child", str(OVERRUN))
    assert overrun.errors >= 1, "the sanitizer missed the read past the end"
    log.info(
        "%s sanitizer names the read past the end the device does not check: %d report(s) against 0, child exit %d",
        level,
        overrun.errors,
        overrun.exit_code,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
