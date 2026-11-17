# Names why CUPTI refused an activity request, so an unavailable kind reads as a cause and a remedy.

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from ....errors import TargetError
from ...exceptions import PermissionRefusal
from . import bindings

# The CUpti_result codes with a cause krn can name, as integers: `int(cupti.Result.X)`.
ERROR_NOT_COMPATIBLE = 14
ERROR_INSUFFICIENT_PRIVILEGES = 35
ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED = 39

# The variable that attaches a CUDA injection profiler before the program runs, and the tools it can name by path.
INJECTION_VARIABLE = "CUDA_INJECTION64_PATH"
_INJECTED_TOOLS = {"nsight-systems": "Nsight Systems", "nsight-compute": "Nsight Compute"}
_MEMORY_MAP = Path("/proc/self/maps")

# The owner's one remedy for a profiling permission refusal, shared by CUPTI counters and ncu.
PRIVILEGE_REMEDY = (
    "as root, either grant the driver's profiler capability to this user (R610 drivers and later: "
    "`setfacl -m u:<user>:r /dev/nvidia-caps/nvidia-cap<minor>`, the profiler-device minor from "
    "/proc/driver/nvidia-caps/sys-minors; no reboot), or set `options nvidia NVreg_RestrictProfilingToAdminUsers=0` "
    "in /etc/modprobe.d, rebuild the initramfs and reboot"
)
PRIVILEGE_REASON = "the driver restricts profiling to administrators"

SUBSCRIBER_REASON = "another CUPTI subscriber already holds the activity API"
SUBSCRIBER_REMEDY = (
    "profile with Feature.MARKERS under Nsight Systems or Nsight Compute, where each launch sits in an NVTX range, or "
    "profile with krn's profiler alone, then retry"
)
# CUPTI's own wording is "the current operation is not compatible with the current state of the object"; another
# attached CUPTI client sets that state, and it is the cause seen under Nsight Systems.
NOT_COMPATIBLE_REASON = "CUPTI's activity state does not allow this request, which an attached CUPTI client sets up"
NOT_COMPATIBLE_REMEDY = (
    "detach the other CUPTI client (unset CUDA_INJECTION64_PATH, or stop Nsight Systems or Nsight Compute), then "
    "retry, or profile with krn's profiler alone"
)

_CAUSES: dict[int, tuple[type[TargetError], str, str]] = {
    ERROR_NOT_COMPATIBLE: (TargetError, NOT_COMPATIBLE_REASON, NOT_COMPATIBLE_REMEDY),
    ERROR_INSUFFICIENT_PRIVILEGES: (PermissionRefusal, PRIVILEGE_REASON, PRIVILEGE_REMEDY),
    ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED: (TargetError, SUBSCRIBER_REASON, SUBSCRIBER_REMEDY),
}


def explain(error: bindings.cupti.cuptiError, feature: str) -> TargetError | None:
    """The TargetError naming the cause of a CUPTI refusal, None for a status krn has no cause for."""
    if error.status not in _CAUSES:
        return None
    cause, reason, action = _CAUSES[error.status]
    return cause(feature, "NVIDIA", reason, action)


def mapped_pathnames() -> frozenset[str]:
    """The file paths this process has mapped, from the kernel's memory map."""
    return frozenset(line.split(maxsplit=5)[-1] for line in _MEMORY_MAP.read_text().splitlines())


def injected_tool() -> TargetError | None:
    """The named refusal when a CUDA injection tool is loaded into this process, None when none is.

    An injected tool holds the CUPTI activity API before krn subscribes. krn's buffer callbacks then abort the process
    on the first flush (free(): invalid pointer on CUPTI's worker thread), so the request is refused before krn
    registers anything. The variable alone is not enough: its library must be mapped, and libcuda maps it when CUDA
    initializes, so the driver is initialized first. A stray variable does not refuse a profile.
    """
    if not (value := os.environ.get(INJECTION_VARIABLE)) or not bindings.has_cuda:
        return None
    bindings.driver.cuInit(0)  # a failure maps nothing, so the check below reads no tool and CUPTI names its own error
    if str(Path(value).resolve()) not in mapped_pathnames():
        return None
    tool = next((name for key, name in _INJECTED_TOOLS.items() if key in value), "a CUDA injection tool")
    reason = f"{tool} is attached through {INJECTION_VARIABLE} and holds the CUPTI activity API"
    return TargetError("CUPTI activity", "NVIDIA", reason, SUBSCRIBER_REMEDY)


@contextmanager
def refusing(feature: str) -> Generator[None]:
    """Raise the named cause in place of CUPTI's bare error; any other error passes through unchanged."""
    try:
        yield
    except bindings.cupti.cuptiError as error:
        cause = explain(error, feature)
        if cause is None:
            raise
        raise cause from error
