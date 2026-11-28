from pathlib import Path

from ...._internals.cuda.toolkit import require
from ...exceptions import PermissionRefusal
from .refusal import PRIVILEGE_REASON, PRIVILEGE_REMEDY

NO_COUNTERS = "ERR_NVGPUCTRPERM"


def nsys() -> Path:
    """The Nsight Systems executable, refused by name with its remedy when no CUDA toolkit installs one."""
    return require("nsys")


def ncu() -> Path:
    """The Nsight Compute executable, refused by name when no CUDA toolkit installs one."""
    return require("ncu")


def check_counters(output: str) -> None:
    """Raise the refusal, with the reason and the owner's remedy, when ncu's output names ERR_NVGPUCTRPERM. Other
    output passes."""
    if NO_COUNTERS in output:
        raise PermissionRefusal("Nsight Compute counters", "NVIDIA", PRIVILEGE_REASON, PRIVILEGE_REMEDY)
