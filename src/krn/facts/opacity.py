from enum import StrEnum, auto

from .._internals.dataclass import value
from .targets import Opaque, Target


class Provenance(StrEnum):
    """Where a fact about a compute comes from: the vendor's documentation, a measurement that recovered it, or
    neither."""

    DOCUMENTED = auto()
    RECOVERED = auto()
    UNKNOWN = auto()


@value
class OpaqueBehavior:
    """One compute whose internal rounding or summation order is not portable."""

    name: str
    operation: str
    compute: Opaque
    provenance: Provenance
    documented: str
    source: str
    recovered: str | None = None
    portable_equal: bool = False

    def __post_init__(self) -> None:
        if not self.documented or not self.source:
            raise ValueError(f"{self.name}: a documented text and a source are required")
        if (self.provenance is Provenance.RECOVERED) != (self.recovered is not None):
            raise ValueError(f"{self.name}: recovered evidence is present exactly when provenance is recovered")
        if self.portable_equal and self.provenance is not Provenance.RECOVERED:
            raise ValueError(f"{self.name}: portable_equal needs recovered evidence, not {self.provenance}")

    def applies_to(self, target: Target) -> bool:
        return self.compute in target.opaque


OPAQUE: tuple[OpaqueBehavior, ...] = (
    OpaqueBehavior(
        name="wgmma FP8 accumulation",
        operation="accumulate.fp8",
        compute=Opaque.WGMMA_FP8,
        provenance=Provenance.RECOVERED,
        documented="PTX ISA gives the wgmma shape and the f32 accumulator type, not how far the partial sums are fused",
        source="PTX ISA, wgmma; krn note on Tile.mma (frontend/memory.py, promote_every); "
        "cuBLASLt FP8 without FAST_ACCUM",
        recovered="a fused total of about 13 significant bits between promotions to f32 on Hopper; GH200, 2026-12-04: "
        "cuBLASLt's FP8 product without FAST_ACCUM, uniform [-1, 1] e4m3 operands, errs by up to 7.9e-3 at K = 512 and "
        "1.5e-2 at K = 4096, where krn's own kernel errs by 0 and 1.1e-5",
    ),
    OpaqueBehavior(
        name="mma.sync fp8 on Ada",
        operation="accumulate.fp8.mma",
        compute=Opaque.MMA_FP8,
        provenance=Provenance.RECOVERED,
        documented="PTX ISA gives the m16n8k32 shape and the f32 accumulator for e4m3 and e5m2 inputs, not how far the "
        "partial sums are fused",
        source="PTX ISA, mma.sync",
        recovered="RTX 4090, 2026-11-30: 1 * 1 plus 2^-j through one instruction, or onto an accumulator of 1, is "
        "exact to j = 13 and loses the small term from j = 14, so a sum keeps 13 bits below its largest addend; the "
        "RTX 5080 (sm_120a) keeps every bit it was tried to (j = 18)",
    ),
    OpaqueBehavior(
        name="mma.sync f16 and bf16",
        operation="accumulate",
        compute=Opaque.MMA_SYNC,
        provenance=Provenance.DOCUMENTED,
        documented="PTX ISA gives the shape and the f32 accumulator for f16 and bf16 inputs, not the order or rounding "
        "of the products inside one instruction",
        source="PTX ISA, mma.sync",
    ),
    OpaqueBehavior(
        name="Apple simdgroup_matrix",
        operation="accumulate",
        compute=Opaque.SIMDGROUP_MATRIX,
        provenance=Provenance.UNKNOWN,
        documented="Metal Shading Language gives the fragment element type of the multiply-accumulate, "
        "not its rounding or summation order",
        source="Metal Shading Language, simdgroup matrix functions",
    ),
    OpaqueBehavior(
        name="cuBLASLt COMPUTE_32F_FAST_TF32",
        operation="accumulate.tf32",
        compute=Opaque.CUBLAS_TF32,
        provenance=Provenance.DOCUMENTED,
        documented="cuBLAS runs f32 operands on Tensor Cores in TF32, which truncates the input mantissas; the "
        "accumulation stays f32",
        source="cuBLAS, cublasLtMatmul compute types",
    ),
    OpaqueBehavior(
        name="cuBLASLt COMPUTE_32F_EMULATED_16BFX9",
        operation="accumulate.bf16x9",
        compute=Opaque.CUBLAS_BF16X9,
        provenance=Provenance.DOCUMENTED,
        documented="cuBLAS computes f32 with BF16x9 splits of the operands, which changes the intermediate arithmetic "
        "rather than rounding each product to f32",
        source="cuBLAS, cublasLtMatmul compute types",
    ),
    OpaqueBehavior(
        name="cuBLASLt FP8 FAST_ACCUM",
        operation="accumulate.fp8.fast",
        compute=Opaque.CUBLAS_FP8_FAST,
        provenance=Provenance.DOCUMENTED,
        documented="the FAST_ACCUM attribute for FP8 operands lets the Tensor Cores accumulate with reduced "
        "intermediate precision, which the library documents as a possible loss of accuracy",
        source="cuBLASLt, CUBLASLT_MATMUL_DESC_FAST_ACCUM",
    ),
)


def opaque_for(target: Target, operation: str) -> OpaqueBehavior | None:
    """The opaque compute that `target` runs for `operation`, or None when no entry serves it there."""
    return next((entry for entry in OPAQUE if entry.operation == operation and entry.applies_to(target)), None)
