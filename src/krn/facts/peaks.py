from collections.abc import Mapping
from types import MappingProxyType

from .._internals.dataclass import value


@value
class ArchitectureRates:
    """FLOP (integer dtypes: operation) a compute unit issues each cycle at a dtype's best rate, dense, with the
    reference that publishes it.

    clock_mhz: the top clock the rates multiply with where the driver reports none."""

    operations_per_cycle: Mapping[str, float]
    reference: str
    clock_mhz: float | None = None

    def __post_init__(self) -> None:
        self.__dict__["operations_per_cycle"] = MappingProxyType(dict(self.operations_per_cycle))


@value
class MemoryRate:
    """A memory system's peak bandwidth in decimal GB/s, with the reference that publishes it."""

    gbs: float
    reference: str


_GA100 = ArchitectureRates(
    operations_per_cycle={"f64": 128, "f32": 128, "tf32": 1024, "f16": 2048, "bf16": 2048, "int8": 4096},
    reference="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/",
)
_GA102 = ArchitectureRates(
    operations_per_cycle={"f64": 4, "f32": 256, "f16": 512, "int8": 2048},
    reference="https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf",
)
_AD10X = ArchitectureRates(
    operations_per_cycle={"f64": 4, "f32": 256, "tf32": 256, "f16": 512, "bf16": 512, "fp8": 2048, "int8": 2048},
    reference="https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf",
)
_GH100 = ArchitectureRates(
    operations_per_cycle={"f64": 256, "f32": 256, "tf32": 2048, "f16": 4096, "bf16": 4096, "fp8": 8192, "int8": 8192},
    reference="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/",
)
_GB20X = ArchitectureRates(
    operations_per_cycle={
        "f32": 256,
        "tf32": 256,
        "f16": 512,
        "bf16": 512,
        "fp8": 2048,
        "fp4": 4096,
        "int8": 2048,
    },
    reference="https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf",
)
_GB10 = ArchitectureRates(
    operations_per_cycle=_GB20X.operations_per_cycle,
    reference="https://www.nvidia.com/en-us/products/workstations/dgx-spark/",
)
_THOR = ArchitectureRates(
    operations_per_cycle={
        "f32": 256,
        "tf32": 4096,
        "f16": 8192,
        "bf16": 8192,
        "fp8": 16384,
        "fp4": 32768,
        "int8": 16384,
    },
    reference="https://developer.nvidia.com/downloads/assets/embedded/secure/jetson/thor/docs/jetson-thor-series-modules-datasheet_ds-11945-001.pdf",
)
_CDNA3 = ArchitectureRates(
    operations_per_cycle={"f64": 256, "f32": 256, "tf32": 1024, "f16": 2048, "bf16": 2048, "fp8": 4096, "int8": 4096},
    reference="https://rocmdocs.amd.com/en/develop/reference/gpu-arch/mi300.html",
)
_APPLE_M4 = ArchitectureRates(
    operations_per_cycle={"f32": 256, "f16": 256, "bf16": 256},
    reference="https://github.com/philipturner/metal-benchmarks",
    clock_mhz=1578,
)
_APPLE_M5 = ArchitectureRates(
    operations_per_cycle={"f32": 256, "f16": 1024, "bf16": 1024},
    reference="https://flopper.io/gpu/apple-m5-ultra for f32; the halves are the power of two over the 122 TOPS that "
    "the matrix units of 80 cores reached on 2026-12-22, since Apple publishes no rate",
    clock_mhz=1611,
)

RATES: Mapping[str, ArchitectureRates | None] = MappingProxyType(
    {
        "sm_75": None,
        "sm_80": _GA100,
        "sm_86": _GA102,
        "sm_89": _AD10X,
        "sm_90a": _GH100,
        "sm_100a": None,
        "sm_103a": None,
        "sm_110a": _THOR,
        "sm_120a": _GB20X,
        "sm_121a": _GB10,
        "gfx942": _CDNA3,
        "gfx950": None,
        "apple_m1": None,
        "apple_m2": None,
        "apple_m3": None,
        "apple_m4": _APPLE_M4,
        "apple_m5": _APPLE_M5,
        "avx2": None,
        "avx512": None,
        "spr": None,
        "neon": None,
        "xe_lp": None,
        "xe2_hpg": None,
    }
)

MEMORY_BANDWIDTH_GBS: Mapping[str, MemoryRate] = MappingProxyType(
    {
        "Apple M4 Pro": MemoryRate(
            gbs=273.0, reference="https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/"
        ),
        "Apple M5 Ultra": MemoryRate(gbs=1200.0, reference="https://support.apple.com/en-us/128107"),
        "NVIDIA GB10": MemoryRate(gbs=273.0, reference=_GB10.reference),
        "NVIDIA Thor": MemoryRate(gbs=273.0, reference=_THOR.reference),
    }
)

DEVICE_RATES: Mapping[tuple[str, str], ArchitectureRates] = MappingProxyType(
    {
        ("sm_86", "RTX 3090"): ArchitectureRates(
            operations_per_cycle={"f64": 4, "f32": 256, "tf32": 256, "f16": 512, "bf16": 512, "int8": 2048},
            reference=_GA102.reference,
        ),
    }
)
