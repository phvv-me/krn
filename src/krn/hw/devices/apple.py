import time
from collections.abc import Callable
from dataclasses import replace
from functools import cache, cached_property
from typing import TYPE_CHECKING

from ...facts.targets import Target

if TYPE_CHECKING:
    from Metal import MTLDevice

try:
    import Foundation
    import Metal
except ImportError:
    Foundation = None
    Metal = None

try:
    import mlx.core as mlx
except ImportError:
    mlx = None

from ..apple import GPUActivity, GPUCounters, native
from ..apple.registry import registry_int
from ..enums import Vendor
from ..libraries import LibraryNotFound
from .base import Availability, DeviceLimits, DeviceMemory, Probe, ReadingAdapter, Sensors, availability, positive

_OFF = "the GPU was powered off for the whole window, so it ran at no clock"
_SHADERS = "/System/Library/CoreServices/default.metallib"
_SHADER_KERNEL = "planarToInterleaved"


def _reading() -> Sensors:
    reading = Sensors(
        temperature_c=native.gpu_temperature(),
        memory_used_bytes=registry_int("AGXAccelerator", "PerformanceStatistics", "In use system memory"),
        utilization_percent=registry_int("AGXAccelerator", "PerformanceStatistics", "Device Utilization %"),
    ).attributed("iokit")
    return replace(
        reading, sources={**reading.sources, **({"temperature_c": "smc"} if reading.temperature_c is not None else {})}
    )


def _counted(reading: Sensors, activity: GPUActivity, top: float) -> Sensors:
    """`reading` with what the counters read over one window: power, energy and the time at each clock."""
    counted = Sensors(
        power_w=activity.watts,
        energy_j=activity.joules,
        clock_mhz=activity.clock_mhz,
        max_clock_mhz=top,
        clock_residency=activity.residency,
        window_s=activity.seconds,
        unavailable={} if activity.clock_mhz is not None else {"clock_mhz": _OFF},
    )
    return reading.updated(counted.attributed("ioreport"))


@cache
def _counters() -> GPUCounters | None:
    """The process's subscription to the GPU's counters, or None on a host that gives none."""
    try:
        return GPUCounters()
    except OSError, LibraryNotFound, AttributeError, ValueError:
        return None


class AppleAdapter(ReadingAdapter):
    """Metal working-set memory is a budget, not dedicated VRAM."""

    def during(self, work: Callable[[], None], every: float | None = None) -> Sensors:
        """The sensors with the power, the energy and the time at each clock of exactly the run of `work`."""
        counters = _counters()
        if counters is None:
            return super().during(work, every)
        parts = counters.during(work, every)
        top = max(counters.clocks_mhz)
        whole = _counted(self.telemetry(), GPUActivity.merged(parts), top)
        return (
            whole if every is None else replace(whole, slices=tuple(_counted(Sensors(), part, top) for part in parts))
        )

    def sample(self, *, interval: float) -> Sensors:
        positive(interval)
        return self.during(lambda: time.sleep(interval))

    @cached_property
    def row(self) -> Target | None:
        """The row of the chip's generation, which its name says."""
        generation = next(iter(self.name.partition("Apple M")[2].split()), "")
        try:
            return Target.of(f"apple_m{generation}")
        except ValueError, KeyError:
            return None


class AppleProbe(Probe[ReadingAdapter]):
    @staticmethod
    def _simd_width(device: MTLDevice) -> int | None:
        """The threads of a SIMD group, which Metal gives only as a pipeline's `threadExecutionWidth`.

        The pipeline is built from a kernel of macOS's own shader library, so no shader source is written; that takes
        about 20 ms. None where the library or the kernel is not there."""
        if Foundation is None:
            return None
        library, _ = device.newLibraryWithURL_error_(Foundation.NSURL.fileURLWithPath_(_SHADERS), None)
        function = None if library is None else library.newFunctionWithName_(_SHADER_KERNEL)
        if function is None:
            return None
        pipeline, _ = device.newComputePipelineStateWithFunction_error_(function, None)
        return None if pipeline is None else pipeline.threadExecutionWidth()

    def _apple(self, device: MTLDevice, index: int) -> AppleAdapter:
        family = max((family for family in range(7, 12) if device.supportsFamily_(1000 + family)), default=0)
        brand = device.name()
        generation = next(iter(brand.partition("Apple M")[2].split()), "")
        architecture = f"apple_m{generation}" if generation.isdigit() else None
        info = _mlx_info()
        mlx_name, mlx_arch = info.get("device_name"), info.get("architecture")
        unified = device.hasUnifiedMemory()
        return AppleAdapter(
            vendor=Vendor.APPLE,
            index=index,
            name=mlx_name if isinstance(mlx_name, str) else device.name(),
            registry_id=device.registryID(),
            architecture=mlx_arch if isinstance(mlx_arch, str) else architecture,
            integrated=unified,
            coherence_facts=unified,
            source="metal",
            memory_facts=DeviceMemory(
                total=_integer(info.get("memory_size")) or device.recommendedMaxWorkingSetSize(),
                recommended_working_set=_integer(info.get("max_recommended_working_set_size"))
                or device.recommendedMaxWorkingSetSize(),
                max_buffer_length=_integer(info.get("max_buffer_length")),
            ),
            limit_facts=DeviceLimits(
                compute_units=native.gpu_core_count(),
                subgroup_size=self._simd_width(device),
                max_threads_per_block=device.maxThreadsPerThreadgroup().width,
                shared_memory_per_block=device.maxThreadgroupMemoryLength(),
            ),
            capabilities=frozenset({f"apple-family-{family}"} if family else set()) | {"fp16"},
            telemetry_reader=_reading,
        )

    def _device(self, device: MTLDevice, index: int) -> ReadingAdapter:
        brand = device.name()
        vendor = next(
            (
                vendor
                for prefix, vendor in (
                    ("Apple", Vendor.APPLE),
                    ("AMD", Vendor.AMD),
                    ("Intel", Vendor.INTEL),
                    ("NVIDIA", Vendor.NV),
                )
                if brand.startswith(prefix)
            ),
            Vendor.UNKNOWN,
        )
        if vendor != Vendor.APPLE:
            return ReadingAdapter(
                vendor=vendor,
                index=index,
                name=brand,
                registry_id=device.registryID(),
                source="metal",
                integrated=device.hasUnifiedMemory(),
                coherence_facts=device.hasUnifiedMemory(),
                memory_facts=DeviceMemory(total=device.recommendedMaxWorkingSetSize()),
                limit_facts=DeviceLimits(
                    max_threads_per_block=device.maxThreadsPerThreadgroup().width,
                    shared_memory_per_block=device.maxThreadgroupMemoryLength(),
                ),
            )
        return self._apple(device, index)

    def available(self) -> Availability:
        if Metal is None:
            return Availability(available=False, reason="Metal: import unavailable")
        return availability("Metal", Metal.MTLCreateSystemDefaultDevice)

    def discover(self) -> tuple[ReadingAdapter, ...]:
        if Metal is None:
            return ()
        default = Metal.MTLCreateSystemDefaultDevice()
        devices = tuple(Metal.MTLCopyAllDevices())
        if not devices and default is not None:
            devices = (default,)
        return tuple(self._device(device, index) for index, device in enumerate(devices))


def _integer(value: str | int | None) -> int | None:
    return value if isinstance(value, int) else None


def _mlx_info() -> dict[str, str | int]:
    if mlx is None:
        return {}
    try:
        return mlx.device_info()
    except RuntimeError, AttributeError, OSError:
        return {}
