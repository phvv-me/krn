from collections.abc import Mapping
from types import MappingProxyType

from .._internals.dataclass import value


@value
class ArchitectureRates:
    operations_per_cycle: Mapping[str, float]
    reference: str

    def __post_init__(self) -> None:
        self.__dict__["operations_per_cycle"] = MappingProxyType(dict(self.operations_per_cycle))


_GA100 = ArchitectureRates(
    operations_per_cycle={"f64": 128, "f32": 128, "tf32": 1024, "f16": 2048, "bf16": 2048, "int8": 4096},
    reference="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/",
)
_GA102 = ArchitectureRates(
    operations_per_cycle={"f64": 4, "f32": 256, "f16": 1024, "int8": 2048},
    reference="https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf",
)
_GH100 = ArchitectureRates(
    operations_per_cycle={"f64": 256, "f32": 256, "tf32": 2048, "f16": 4096, "bf16": 4096, "fp8": 8192, "int8": 8192},
    reference="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/",
)
_GB20X = ArchitectureRates(
    operations_per_cycle={"f32": 256},
    reference="https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf",
)
_CDNA3 = ArchitectureRates(
    operations_per_cycle={"f64": 256, "f32": 256, "tf32": 1024, "f16": 2048, "bf16": 2048, "fp8": 4096, "int8": 4096},
    reference="https://rocmdocs.amd.com/en/develop/reference/gpu-arch/mi300.html",
)

RATES: Mapping[str, ArchitectureRates | None] = MappingProxyType(
    {
        "sm_75": None,
        "sm_80": _GA100,
        "sm_86": _GA102,
        "sm_89": None,
        "sm_90a": _GH100,
        "sm_100a": None,
        "sm_103a": None,
        "sm_110a": None,
        "sm_120a": _GB20X,
        "sm_121a": None,
        "gfx942": _CDNA3,
        "gfx950": None,
        "apple_m1": None,
        "apple_m2": None,
        "apple_m3": None,
        "apple_m4": None,
        "apple_m5": None,
        "avx2": None,
        "avx512": None,
        "spr": None,
        "neon": None,
        "xe_lp": None,
    }
)

MEMORY_BANDWIDTH_GBS: Mapping[str, float] = MappingProxyType({"Apple M4 Pro": 273.0})

DEVICE_RATES: Mapping[tuple[str, str], ArchitectureRates] = MappingProxyType(
    {
        ("sm_86", "RTX 3090"): ArchitectureRates(
            operations_per_cycle={"f64": 4, "f32": 256, "tf32": 256, "f16": 1024, "bf16": 512, "int8": 2048},
            reference=_GA102.reference,
        ),
        ("sm_120a", "RTX 5080"): ArchitectureRates(
            operations_per_cycle={"f32": 256, "tf32": 256, "f16": 1024, "bf16": 512, "fp8": 2048, "int8": 2048},
            reference=_GB20X.reference,
        ),
    }
)
