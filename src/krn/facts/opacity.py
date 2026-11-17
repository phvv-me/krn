"""Opaque matrix instructions and library compute modes: what the vendor documents, what was recovered on hardware, and
whether either says the bits equal the portable arithmetic. An entry is evidence about one compute, never a promise
that its bits repeat across targets.

Sources: PTX ISA (wgmma, mma.sync), Metal Shading Language (simdgroup matrix functions), cuBLAS and cuBLASLt compute
types, and the krn note on `Tile.mma` in `frontend/memory.py` for the recovered Hopper FP8 accumulation.
"""

from enum import StrEnum, auto

from krn._internals.dataclass import value

from .targets import Opaque, Target


class Provenance(StrEnum):
    DOCUMENTED = auto()  # the vendor's text describes the behavior, including what it leaves open
    RECOVERED = auto()  # measured or reverse-engineered on hardware; the recorded evidence is required
    UNKNOWN = auto()  # the vendor leaves the behavior unstated and nothing has been recovered


@value
class OpaqueBehavior:
    """One compute whose internal rounding or summation order is not portable.

    `operation` names the compute a lowering emits, and `compute` is the capability of the targets that run it: a
    target lists it in its `opaque` field. `portable_equal` claims the bits equal the portable arithmetic, which only
    recovered evidence can support.
    """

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
        source="PTX ISA, wgmma; krn note on Tile.mma (frontend/memory.py, promote_every)",
        recovered="a fused total of about 13 significant bits between promotions to f32 on Hopper",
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
