"""The host CPU, and how much of the machine this process may use."""

import os
import platform
import subprocess
from contextlib import suppress
from pathlib import Path

from .._internals.dataclass import value
from .enums import Vendor

try:
    import archspec.cpu as archspec
except ImportError:
    archspec = None

_VENDORS = {
    "Apple": Vendor.APPLE,
    "GenuineIntel": Vendor.INTEL,
    "Intel": Vendor.INTEL,
    "AuthenticAMD": Vendor.AMD,
    "AMD": Vendor.AMD,
    "ARM": Vendor.ARM,
}


@value
class CPU:
    """The host CPU, with the instruction sets its OS reports."""

    name: str
    vendor: Vendor
    features: frozenset[str] = frozenset()

    @property
    def arch(self) -> str:
        """The compiler row it runs: the widest x86 one its features allow, or NEON."""
        if platform.machine() in {"arm64", "aarch64"}:
            return "neon"
        return "spr" if "amx_tile" in self.features else "avx512" if "avx512f" in self.features else "avx2"

    @classmethod
    def detect(cls) -> CPU:
        """The CPU as sysctl names it on macOS, and archspec on Linux; archspec runs sysctl too, and knows no M5."""
        with suppress(OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            if platform.system() == "Darwin":
                command = "/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"
                name = subprocess.run(command, capture_output=True, text=True, check=True, timeout=5).stdout.strip()
                return cls(name=name, vendor=_VENDORS.get(name.partition(" ")[0], Vendor.UNKNOWN))
            if archspec is not None:
                cpu = archspec.host()
                vendor = _VENDORS.get(cpu.vendor, Vendor.UNKNOWN)
                return cls(name=cpu.name, vendor=vendor, features=frozenset(cpu.features))
        return cls(name=platform.processor() or platform.machine(), vendor=Vendor.UNKNOWN)


@value
class Limits:
    """The CPUs and the memory this process may use, None where nothing bounds them."""

    cpu_affinity: frozenset[int] | None = None
    usable_cpus: float
    cpu_quota: float | None = None
    memory_bytes: int | None = None

    @classmethod
    def detect(cls) -> Limits:
        """The process's affinity, which macOS has none of, within the tightest quota of its cgroup and its parents."""
        read = getattr(os, "sched_getaffinity", None)
        affinity = None if read is None else frozenset(read(0))
        quota, memory = _cgroup_limits()
        count = float(len(affinity) if affinity is not None else os.process_cpu_count() or 1)
        usable = count if quota is None else min(count, quota)
        return cls(cpu_affinity=affinity, usable_cpus=usable, cpu_quota=quota, memory_bytes=memory)


def _cgroup_limits(mount: Path = Path("/sys/fs/cgroup")) -> tuple[float | None, int | None]:
    """The tightest CPU quota in cores and memory limit in bytes among this process's control group and its parents."""
    membership = _read(Path("/proc/self/cgroup")).splitlines()
    group = mount / next((line[3:] for line in membership if line.startswith("0::")), "/").lstrip("/")
    groups = [each for each in (group, *group.parents) if each.is_relative_to(mount)]
    quotas = [_read(each / "cpu.max").split() for each in groups]
    memory = [_read(each / "memory.max") for each in groups]
    return (
        min((int(quota[0]) / int(quota[1]) for quota in quotas if quota and quota[0] != "max"), default=None),
        min((int(limit) for limit in memory if limit.isdigit()), default=None),
    )


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""
