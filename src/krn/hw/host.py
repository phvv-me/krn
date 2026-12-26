import os
import platform
import sys
import sysconfig
from contextlib import suppress
from functools import cached_property

from .._internals.dataclass import value

try:
    import psutil
except ImportError:
    psutil = None

try:
    import archspec.cpu as archspec
except ImportError:
    archspec = None

from patos import value_dispatch

from . import native
from .apple import native as apple_native
from .caches import CPUCache, caches
from .enums import Vendor
from .platforms import otherwise, system_key

_VECTOR_FEATURES = ((512, "avx512f"), (256, "avx"), (128, "sse2"), (128, "asimd"), (128, "advsimd"))
_SCALABLE_VECTORS = ("/proc/sys/abi/sve_default_vector_length", "/proc/sys/abi/sme_default_vector_length")


@value_dispatch(kind="system")
def os_description() -> tuple[str, str]:
    raise NotImplementedError("pass system=: Darwin and Linux are described")


@os_description.register("Linux")
def _linux_description() -> tuple[str, str]:
    try:
        info = platform.freedesktop_os_release()
    except OSError:
        info = {}
    return info.get("NAME", "Linux"), info.get("VERSION_ID", platform.release())


@os_description.register("Darwin")
def _mac_description() -> tuple[str, str]:
    return "macOS", platform.mac_ver()[0]


@value
class OS:
    system: str
    release: str
    distribution: str
    distribution_version: str
    architecture: str
    rosetta: bool = False

    @classmethod
    def detect(cls) -> OS:
        distribution, version = os_description(system=system_key())
        return cls(
            system=system_key(),
            release=platform.release(),
            distribution=distribution,
            distribution_version=version,
            architecture=platform.machine(),
        )


@value_dispatch(kind="system")
def cpu_identity() -> tuple[str, Vendor, frozenset[str], str | None, int | None]:
    return platform.processor() or platform.machine(), Vendor.UNKNOWN, frozenset(), None, None


@cpu_identity.register("Linux")
def _linux_cpu() -> tuple[str, Vendor, frozenset[str], str | None, int | None]:
    if archspec is None:
        return cpu_identity()
    try:
        cpu = archspec.host()
        vendor = {
            "GenuineIntel": Vendor.INTEL,
            "AuthenticAMD": Vendor.AMD,
            "Intel": Vendor.INTEL,
            "AMD": Vendor.AMD,
            "ARM": Vendor.ARM,
        }.get(cpu.vendor, Vendor.UNKNOWN)
        return cpu.name, vendor, frozenset(cpu.features), cpu.name, cpu.generation
    except OSError, ValueError, RuntimeError:
        return cpu_identity()


@cpu_identity.register("Darwin")
def _mac_cpu() -> tuple[str, Vendor, frozenset[str], str | None, int | None]:
    """The CPU names itself through sysctl, never through a GPU: an eGPU's vendor is not the CPU's."""
    brand = apple_native.sysctl_text("machdep.cpu.brand_string")
    if brand is None:
        return cpu_identity()
    vendor = next(
        (
            vendor
            for prefix, vendor in (("Apple", Vendor.APPLE), ("Intel", Vendor.INTEL), ("AMD", Vendor.AMD))
            if brand.startswith(prefix)
        ),
        Vendor.UNKNOWN,
    )
    return brand, vendor, apple_native.cpu_features(), None, None


@value_dispatch(kind="system")
def core_split() -> tuple[int | None, int | None]:
    return None, None


@core_split.register("Darwin")
def _mac_split() -> tuple[int | None, int | None]:
    return apple_native.sysctl_int("hw.perflevel0.physicalcpu"), apple_native.sysctl_int("hw.perflevel1.physicalcpu")


@core_split.register("Linux")
def _linux_split() -> tuple[int | None, int | None]:
    classes = native.core_classes()
    performance, efficiency = (
        native.physical_cores(classes[name]) if name in classes else None for name in ("performance", "efficiency")
    )
    return performance, efficiency


@value_dispatch(kind="system")
def frequency() -> float | None:
    return None


@frequency.register("Linux")
def _cpu_frequency() -> float | None:
    if psutil is None:
        return None
    try:
        reading = psutil.cpu_freq()
        return reading.max if reading is not None else None
    except OSError, NotImplementedError:
        return None


otherwise(frequency, "Darwin")


@value_dispatch(kind="system")
def scalable_vectors() -> tuple[int | None, int | None]:
    """The lengths in bits of Arm's scalable vectors, SVE and the streaming mode of its matrix extension."""
    return None, None


@scalable_vectors.register("Linux")
def _linux_vectors() -> tuple[int | None, int | None]:
    vector, streaming = (native.read_int(path) for path in _SCALABLE_VECTORS)
    return _bits(vector), _bits(streaming)


@scalable_vectors.register("Darwin")
def _mac_vectors() -> tuple[int | None, int | None]:
    return None, _bits(apple_native.sysctl_int("hw.optional.arm.sme_max_svl_b"))


def _bits(octets: int | None) -> int | None:
    return octets * 8 if octets else None


@value
class CPU:
    """The host CPU. Cache sizes are bytes and vector widths bits.

    `vector_bits` is the widest SIMD register of the ordinary instructions (SSE, AVX, NEON or SVE at the vector length
    the OS gives new processes) and `streaming_vector_bits` the vector length of Arm's streaming mode."""

    name: str
    vendor: Vendor = Vendor.UNKNOWN
    architecture: str
    logical_cores: int
    physical_cores: int | None = None
    performance_cores: int | None = None
    efficiency_cores: int | None = None
    features: frozenset[str] = frozenset()
    caches: tuple[CPUCache, ...] = ()
    vector_bits: int | None = None
    streaming_vector_bits: int | None = None
    max_mhz: float | None = None
    microarchitecture: str | None = None
    generation: int | None = None

    @cached_property
    def cache_line_size(self) -> int | None:
        """The cache line in bytes, the largest any cache uses; None where the OS did not report one."""
        return max((cache.line_size for cache in self.caches if cache.line_size), default=None)

    @classmethod
    def detect(cls) -> CPU:
        name, vendor, features, microarchitecture, generation = cpu_identity(system=system_key())
        performance, efficiency = core_split(system=system_key())
        scalable, streaming = scalable_vectors(system=system_key())
        widths = (width for width, feature in _VECTOR_FEATURES if feature in features)
        return cls(
            name=name,
            vendor=vendor,
            architecture=platform.machine(),
            logical_cores=(psutil.cpu_count(logical=True) if psutil else os.cpu_count()) or 1,
            physical_cores=psutil.cpu_count(logical=False) if psutil else None,
            performance_cores=performance,
            efficiency_cores=efficiency,
            features=features,
            caches=caches(system=system_key()),
            vector_bits=max((*widths, scalable or 0)) or None,
            streaming_vector_bits=streaming,
            max_mhz=frequency(system=system_key()),
            microarchitecture=microarchitecture,
            generation=generation,
        )


@value_dispatch(kind="system")
def cgroup_limits() -> tuple[float | None, int | None]:
    return None, None


@cgroup_limits.register("Linux")
def _linux_limits() -> tuple[float | None, int | None]:
    return native.cgroup_limits()


otherwise(cgroup_limits, "Darwin")


def cpu_affinity() -> frozenset[int] | None:
    """The CPUs this process may run on; None on macOS, which has no CPU affinity."""
    affinity = getattr(os, "sched_getaffinity", None)
    return None if affinity is None else frozenset(affinity(0))


@value
class Limits:
    cpu_affinity: frozenset[int] | None = None
    usable_cpus: float
    cpu_quota: float | None = None
    memory_bytes: int | None = None
    masks: tuple[tuple[str, str], ...] = ()

    @classmethod
    def detect(cls) -> Limits:
        affinity = cpu_affinity()
        quota, memory = cgroup_limits(system=system_key())
        count = float(len(affinity) if affinity is not None else os.process_cpu_count() or 1)
        return cls(
            cpu_affinity=affinity,
            usable_cpus=min(count, quota) if quota is not None else count,
            cpu_quota=quota,
            memory_bytes=memory,
            masks=tuple(
                (key, os.environ[key])
                for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ZE_AFFINITY_MASK")
                if key in os.environ
            ),
        )


@value
class Memory:
    total: int | None
    page_size: int
    available: int | None = None
    swap_total: int | None = None
    swap_used: int | None = None
    cgroup_limit: int | None = None

    @classmethod
    def detect(cls, limits: Limits) -> Memory:
        memory = psutil.virtual_memory() if psutil else None
        try:
            swap = psutil.swap_memory() if psutil else None
        except OSError, NotImplementedError:
            swap = None
        total = memory.total if memory else None
        limit = limits.memory_bytes
        return cls(
            total=total,
            available=memory.available if memory else None,
            page_size=os.sysconf("SC_PAGE_SIZE"),
            swap_total=swap.total if swap else None,
            swap_used=swap.used if swap else None,
            cgroup_limit=limit if limit is not None and total is not None and limit < total else None,
        )


@value
class Volume:
    path: str
    total: int
    free: int
    used_fraction: float

    @classmethod
    def detect(cls, path: str = "/") -> Volume:
        if psutil is None:
            raise OSError("psutil unavailable")
        usage = psutil.disk_usage(path)
        return cls(
            path=path, total=usage.total, free=usage.free, used_fraction=usage.used / usage.total if usage.total else 0
        )

    @classmethod
    def detect_all(cls) -> tuple[Volume, ...]:
        """Every writable volume; a sealed system image is always full, and one unmounted while listed is left out."""
        if psutil is None:
            return ()
        result = []
        writable = (p.mountpoint for p in psutil.disk_partitions() if "ro" not in p.opts.split(","))
        for path in dict.fromkeys(["/", *writable]):
            with suppress(OSError):
                result.append(cls.detect(path))
        return tuple(result)


@value
class PythonRuntime:
    version: str
    implementation: str
    free_threaded: bool
    gil_enabled: bool
    executable: str

    @classmethod
    def detect(cls) -> PythonRuntime:
        return cls(
            version=platform.python_version(),
            implementation=platform.python_implementation(),
            free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
            gil_enabled=sys._is_gil_enabled(),
            executable=sys.executable,
        )
