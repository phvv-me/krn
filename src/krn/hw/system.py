"""The devices of this machine, found once a process."""

import logging
import sys
from functools import cache, cached_property
from importlib import import_module

import psutil

from .._internals.dataclass import value
from ..errors import TargetError
from ..facts.targets import Target
from .devices.base import Adapter, DeviceLimits, DeviceMemory
from .enums import DeviceKind
from .host import CPU, Limits

logger = logging.getLogger(__name__)


@cache
def _gpus() -> tuple[Adapter, ...]:
    """The GPUs each vendor's runtime lists, NVIDIA's first, then AMD's and Intel's.

    A vendor's module is imported only on a platform it exists for, and does not import without that vendor's extra."""
    found: list[Adapter] = []
    for name in ("apple",) if sys.platform == "darwin" else ("nv", "amd", "intel"):
        try:
            found += import_module(f".devices.{name}", __package__).gpus()
        except (ImportError, OSError, RuntimeError, TargetError, ValueError) as error:
            logger.debug("no %s GPU: %s", name, error)
    return tuple(found)


@value
class System:
    """This machine: its GPUs and its host CPU."""

    @cached_property
    def adapters(self) -> tuple[Adapter, ...]:
        """The GPUs this process sees, whose runtimes have applied CUDA_VISIBLE_DEVICES and its like."""
        return _gpus()

    @cached_property
    def cpu(self) -> CPU:
        return CPU.detect()

    @cached_property
    def cpu_adapter(self) -> Adapter:
        """The host CPU, whose compute units are the CPUs this process may use: its affinity within its cgroup's
        quota."""
        return Adapter(
            vendor=self.cpu.vendor,
            kind=DeviceKind.CPU,
            name=self.cpu.name,
            source="host",
            architecture=self.cpu.arch,
            memory=DeviceMemory(total=psutil.virtual_memory().total),
            limits=DeviceLimits(compute_units=max(1, int(Limits.detect().usable_cpus))),
        )

    @property
    def cpu_target(self) -> Target:
        """The host CPU's compiler row."""
        return Target.of(self.cpu.arch)

    @staticmethod
    def forget() -> None:
        """Drop the GPUs found, so the next `System` asks the runtimes again."""
        _gpus.cache_clear()
