"""Precision-losing math, each name paired with the strict `krn.math` function of the same name and signature.

Each function is its own operation, declared with numerics FAST. Its definition states the accuracy its vendor gives the
fast form, as the vendor's own sources state it, or as measured on the named device. Bounds apply only in the stated
ranges. The strict functions use precise math. A fused multiply-add gives up no precision, so it is `krn.math.fma`.

Apple: every fast function prints the precise `air.*` form of the same function, since Metal's `air.fast_*` forms are
never used, so the two targets differ in the bits of a result, not in its accuracy class. Apple also flushes float32
subnormals for strict and fast math alike: the module is built with denormals disabled, so `sqrt(1e-40)` is 0 on every
Apple row, and a subnormal operand or result reads as zero wherever the function flushes it.

CPU: no approximate native form exists, so each fast function is its strict function, with the accuracy measured for
that function on neon. The CPU keeps float32 subnormals and flushes none.
"""

from typing import overload

from krn._internals.forms import Unary
from krn._internals.operation import Approximation, Fast, Numerics, numerics, operation
from krn.facts.targets import CPU, NV, Apple
from krn.frontend.tensor import Tensor
from krn.frontend.tile import Rank, Tile
from krn.types.numbers.floating import bf16, f16, f32, fp

from .. import math as strict

CUDA_SOURCE = "vendor-tested (CUDA Programming Guide, intrinsic functions)"
METAL_SOURCE = "vendor-tested (Metal Shading Language, Numerical Compliance)"
CUDA_UNMEASURED = "the CUDA guide states no special-value rule for this intrinsic; unmeasured here (needs CUDA run)"
CUDA_FLUSH = "CUDA __ intrinsics may flush float32 denormal inputs/results; no surrounding arithmetic is relaxed"
METAL_FLUSH = "float32 subnormals flush as in strict math (module docstring); no surrounding arithmetic is relaxed"
CUDA_KEEPS = "no additional relaxation of surrounding arithmetic or compiler denormal mode"
CPU_KEEPS = "the CPU keeps float32 subnormals, so it flushes none, and no surrounding arithmetic is relaxed"
CPU_SAMPLE = (
    "structured float32 sweep of test_ulp_accuracy N4 (every 1024th pattern, and the first and last 4096 of each "
    "binade), measured on neon (arm64), the only CPU host here, 2026-11-13; the x86 CPU rows are unmeasured"
)


def _cpu(function: str, ulp: float, detail: str) -> Approximation:
    """The CPU row of `function`: the precise strict function, since a CPU has no approximate form of it.

    ulp: its bound on the sweep, in ULP.
    detail: its measured special values.
    """
    return Approximation(
        accuracy=f"CPU: no approximate native form, so the precise strict krn.math.{function} is used, at most {ulp} "
        f"ULP on the hosts measured, neon and avx2 with glibc, whose own libm sets it; {detail}",
        relaxation=CPU_KEEPS,
        ulp=ulp,
        sample=CPU_SAMPLE,
    )


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: <= 3 ulp on positive finite x (relative error <= 2**-23), special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_KEEPS,
    ),
    apple=Approximation(
        accuracy="Apple: the precise llvm.sqrt.f32 form, special values: measured on apple_m4: sqrt(-0) = -0; "
        "sqrt(-1), sqrt(-inf) and sqrt(NaN) are NaN; sqrt(inf) = inf; a subnormal input reads as 0 "
        "(sqrt(1e-40) = 0). Measured on apple_m4 over every finite normal input: 0.5 ULP, correctly rounded; "
        f"{METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=0.5,
        sample="exhaustive float32 patterns with a finite normal input, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "sqrt",
        0.5,
        "IEEE square root; special values measured on neon: sqrt(-0) = -0; sqrt(-1), sqrt(-inf) and sqrt(NaN) are NaN; "
        "sqrt(inf) = inf; a subnormal input is kept (sqrt(1e-40) = 9.99997e-21)",
    ),
)
@numerics(Numerics.FAST)
@operation
def sqrt[F: fp](x: F) -> F:
    """Approximate square root, the fast form of `krn.math.sqrt`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: Apple from apple_m1: Apple7.

    """
    return strict.sqrt(x)


@sqrt.specialize(target=CPU)
@sqrt.specialize(target=Apple)
@sqrt.specialize(target=NV)
def _sqrt_of_a_half(x: f16 | bf16):
    """The fast square root of a half: the fast f32 form, rounded once."""
    return sqrt(x.to(f32)).to(x.dtype)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: the approximate rsqrt.approx.f32 instruction (llvm.nvvm.rsqrt.approx.f); its bound is measured "
        f"on a card, round pending; special values: {CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_KEEPS,
    ),
    apple=Approximation(
        accuracy="Apple: Metal's fast rsqrt (air.fast_rsqrt.f32), bound measured on apple_m4 over every float32 with a "
        "finite normal result; special values: measured on apple_m4: rsqrt(+0) = inf, "
        "rsqrt(-0) = -inf, rsqrt(inf) = 0; rsqrt(-1), rsqrt(-inf) and rsqrt(NaN) are NaN; a subnormal input reads as 0 "
        f"(rsqrt(1e-40) = inf); {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=0.82,
        sample="exhaustive float32 bit patterns, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "rsqrt",
        0.5,
        "1 / sqrt(x) in float32, corrected by one Newton step on its exact residual, with no float64 inside; "
        "special values: rsqrt(+0) = inf, rsqrt(-0) = -inf, "
        "rsqrt(inf) = 0; rsqrt(-inf), rsqrt(-1) and rsqrt(NaN) are NaN; a subnormal input is kept "
        "(rsqrt(1e-40) = 1e20)",
    ),
)
@numerics(Numerics.FAST)
@operation
def rsqrt[F: fp](x: F) -> F:
    """Reciprocal square root, the fast form of `krn.math.rsqrt`; NVIDIA prints the approximate `rsqrt.approx`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: Apple from apple_m1: Apple7.

    """
    return strict.rsqrt(x)


@Unary
@Fast(
    nv=Approximation(
        accuracy=f"CUDA: <= 1 ulp on the input range, special values: {CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation="rcp.approx.ftz flushes float32 subnormal inputs and results to zero; no surrounding arithmetic is "
        "relaxed",
    ),
    apple=Approximation(
        accuracy="Apple: the precise fdiv form of 1 / x (Metal's fast division is not used), special values: "
        "measured on apple_m4: reciprocal(+0) = inf, reciprocal(-0) = -inf, reciprocal(+-inf) = +-0, "
        "reciprocal(NaN) = NaN. Measured on apple_m4 over every finite normal input: 0.5 ULP, correctly rounded; "
        f"{METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=0.5,
        sample="exhaustive float32 patterns with a finite normal input, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "recip",
        0.5,
        "IEEE 1 / x; special values measured on neon: recip(+0) = inf, recip(-0) = -inf, recip(+-inf) = +-0, "
        "recip(NaN) = NaN; recip(1e-40) = inf",
    ),
)
@numerics(Numerics.FAST)
@operation
def recip[F: fp](x: F) -> F:
    """Approximate reciprocal, the fast form of `krn.math.recip`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: Apple from apple_m1: Apple7.

    """
    return strict.recip(x)


@Fast(
    nv=Approximation(
        accuracy="CUDA: <= 2 ulp on |y| in [2**-126, 2**126], special values: for 2**126 < |y| < 2**128 finite x "
        "gives 0 and infinite x gives NaN (the relaxation note; unmeasured here, needs CUDA run); "
        f"{CUDA_SOURCE}",
        relaxation="for 2**126 < |y| < 2**128, finite x gives zero and infinite x gives NaN",
    ),
    apple=Approximation(
        accuracy="Apple: the precise fdiv form of x / y (not Metal's fast division), special values: measured on "
        "apple_m4: -1 / 0 = -inf, -1000 / 0 = -inf and inf / 0 = inf; 0/0, -0/-0 and inf/inf are NaN; a subnormal "
        f"operand reads as 0 (1e-40 / 3 = 0). Measured on apple_m4 over a seeded sample of 2**26 operand pairs: at "
        f"most 0.5 ULP, correctly rounded; {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=0.5,
        sample="seeded sample of 2**26 operand pairs (magnitudes 2**-60..2**60), apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "div",
        0.5,
        "IEEE x / y; special values measured on neon: 1 / 0 = inf, 0 / 0 is NaN, -1 / 0 = -inf, inf / 2 = inf, "
        "2 / inf = 0, NaN propagates; a subnormal result is kept (1e-40 / 3 = 3.33e-41)",
    ),
)
@numerics(Numerics.FAST)
@operation
def div[F: fp](x: F, y: F | float) -> F:
    """Approximate division, the fast form of `krn.math.div`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.div(x, y)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: <= 2 + floor(abs(1.173*x)) ulp on finite normal results, special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: Metal's fast exp (air.fast_exp.f32). Exhaustive over float32 with |x| < 2: at most 2.56 ULP. "
        "For 2 <= |x| <= 2**32 the worst measured errors are 63.8 ULP at x = -86.65 (near the flush boundary) and "
        "58.3 ULP at x = 63.8 (apple_m4). Special values measured on apple_m4: exp(inf) = inf, exp(-inf) = 0, "
        "exp(NaN) = NaN; "
        "exp(1000) = inf and exp(-1000) = 0; exp(-88) = 0, where the exact value is subnormal; "
        f"{METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=63.82,
        sample="exhaustive float32 patterns with a finite normal result, apple_m4, 2026-11-13; "
        "worst 63.8 ULP at x = -86.65",
    ),
    cpu=_cpu(
        "exp",
        0.514,
        "special values measured on neon: exp(inf) = inf, exp(-inf) = 0, exp(NaN) = NaN; exp(1000) = inf and "
        "exp(-1000) = 0; a subnormal result is kept (exp(-88) = 6.05e-39)",
    ),
)
@numerics(Numerics.FAST)
@operation
def exp[F: fp](x: F) -> F:
    """Approximate exponential, the fast form of `krn.math.exp`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.exp(x)


@exp.specialize(target=CPU)
@exp.specialize(target=Apple)
@exp.specialize(target=NV)
def _exp_of_a_half(x: f16 | bf16):
    """The fast exponential of a half: the fast f32 form, rounded once."""
    return exp(x.to(f32)).to(x.dtype)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: the approximate ex2.approx.f32 instruction (llvm.nvvm.ex2.approx.f); its bound is measured "
        f"on a card, round pending; special values: {CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_KEEPS,
    ),
    apple=Approximation(
        accuracy="Apple: Metal's fast exp2 (air.fast_exp2.f32), bound measured on apple_m4 over every float32 with a "
        "finite "
        "normal result; special values: measured on apple_m4: exp2(inf) = inf, exp2(-inf) = 0, exp2(NaN) = NaN; "
        f"exp2(1000) = inf and exp2(-1000) = 0; {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=1.53,
        sample="exhaustive float32 bit patterns, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "exp2",
        0.514,
        "special values measured on neon: exp2(inf) = inf, exp2(-inf) = 0, exp2(NaN) = NaN; exp2(1000) = inf and "
        "exp2(-1000) = 0; the smallest subnormal is kept (exp2(-149) = 1.4e-45)",
    ),
)
@numerics(Numerics.FAST)
@operation
def exp2[F: fp](x: F) -> F:
    """Base-two exponential, the fast form of `krn.math.exp2`; NVIDIA prints the approximate `ex2.approx` instruction.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: Apple from apple_m1: Apple7.

    """
    return strict.exp2(x)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: <= 2 + floor(abs(2.97*x)) ulp on finite normal results, special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: the precise air.exp10 form (not Metal's air.fast_*), special values: measured on "
        "apple_m4: exp10(inf) = inf, exp10(-inf) = 0, exp10(NaN) = NaN; exp10(1000) = inf and "
        f"exp10(-1000) = 0; exp10(2) = 100. Measured on apple_m4 over every finite float32 with a finite normal "
        f"result: at most 1.53 ULP; {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=1.53,
        sample="exhaustive float32 patterns with a finite normal result, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "exp10",
        0.5,
        "special values measured on neon: exp10(2) = 100, exp10(inf) = inf, exp10(-inf) = 0, exp10(NaN) = NaN; "
        "exp10(1000) = inf and exp10(-1000) = 0; exp10(-45) = 1.4e-45",
    ),
)
@numerics(Numerics.FAST)
@operation
def exp10[F: fp](x: F) -> F:
    """Approximate base-ten exponential, the fast form of `krn.math.exp10`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.exp10(x)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: <= 3 ulp on x > 0 outside [0.5, 2]; absolute error <= 2**-21.41 on [0.5, 2], special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: the precise air.log form (Metal's air.fast_* forms are not used), special values: "
        "measured on apple_m4: log(+-0) = -inf, log(-1) = NaN, log(inf) = inf, log(-inf) and log(NaN) are NaN; a "
        f"subnormal input reads as 0 (log(1e-40) = -inf); {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
    ),
    cpu=_cpu(
        "log",
        0.81,
        "0.554 on neon and 0.808 on avx2; "
        "special values measured on neon: "
        "log(+-0) = -inf, log(-1) = NaN, log(inf) = inf, log(-inf) and log(NaN) are NaN; a subnormal input is kept "
        "(log(1e-40) = -92.1)",
    ),
)
@numerics(Numerics.FAST)
@operation
def log[F: fp](x: F) -> F:
    """Approximate natural logarithm, the fast form of `krn.math.log`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.log(x)


@log.specialize(target=CPU)
@log.specialize(target=Apple)
@log.specialize(target=NV)
def _log_of_a_half(x: f16 | bf16):
    """The fast natural logarithm of a half: the fast f32 form, rounded once."""
    return log(x.to(f32)).to(x.dtype)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: the ulp bound on x > 0 outside [0.5, 2] is unmeasured (a card round found 0.264 outside the "
        "stated 2 ulp); absolute error <= 2**-22 on [0.5, 2], special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: Metal's fast log2 (air.fast_log2.f32). Exhaustive over every finite positive normal float32 "
        "result: at most 2.97 ULP. Special values measured on apple_m4: log2(+-0) = -inf, log2(-1) = NaN, "
        "log2(inf) = inf, "
        "log2(-inf) = NaN, log2(NaN) = NaN; a subnormal input reads as 0 (log2(1e-40) = -inf); "
        f"{METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=2.97,
        sample="exhaustive float32 patterns with a finite positive normal result, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "log2",
        0.76,
        "0.501 on neon and 0.751 on avx2; "
        "special values measured on neon: log2(+-0) = -inf, log2(-1) = NaN, log2(inf) = inf, log2(-inf) and log2(NaN) "
        "are NaN; a subnormal input is kept (log2(1e-40) = -132.9)",
    ),
)
@numerics(Numerics.FAST)
@operation
def log2[F: fp](x: F) -> F:
    """Approximate base-two logarithm, the fast form of `krn.math.log2`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.log2(x)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: <= 3 ulp on x > 0 outside [0.5, 2]; absolute error <= 2**-24 on [0.5, 2], special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: the precise air.log10 form (not Metal's air.fast_*), special values: measured on "
        "apple_m4: log10(+-0) = -inf, log10(-1) = NaN, log10(inf) = inf, log10(-inf) and log10(NaN) are NaN; a "
        "subnormal input reads as 0 (log10(1e-40) = -inf). Measured on apple_m4 over every finite positive normal "
        f"input: at most 2.93 ULP; {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=2.93,
        sample="exhaustive float32 patterns with a finite positive normal input, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "log10",
        1.84,
        "0.502 on neon and 1.834 on avx2; "
        "special values measured on neon: log10(+-0) = -inf, log10(-1) = NaN, log10(inf) = inf, log10(-inf) and "
        "log10(NaN) are NaN; a subnormal input is kept (log10(1e-40) = -40)",
    ),
)
@numerics(Numerics.FAST)
@operation
def log10[F: fp](x: F) -> F:
    """Approximate base-ten logarithm, the fast form of `krn.math.log10`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.log10(x)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA (PTX ISA 9.5, sin.approx.f32): absolute error <= 2**-20.5 on [-2*pi, 2*pi] and 2**-14.7 on "
        "[-100*pi, 100*pi]; beyond that the error is unbounded and unmeasured, so use krn.math.sin for large "
        "arguments; no ulp bound near zeros, special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: Metal's fast sin (air.fast_sin.f32). Exhaustive over float32 with |x| < 2: at most 2.75 ULP. "
        "For larger |x| no ULP bound holds near the zeros of sin: measured on apple_m4, sin(4) and sin(10) are "
        "within 0.3 ULP "
        "and sin(1e5) within 0.12 ULP, but sin(1e9) = 0 where the exact value is 0.5458; use krn.math.sin for large "
        "arguments. Special values measured on apple_m4: sin(+-inf) = 0 and sin(NaN) = 0 (not NaN), sin(-0) = -0, "
        f"sin(1e-40) = 1e-40; {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        sample="exhaustive float32 patterns with |x| < 2, apple_m4, 2026-11-13; larger |x| sampled",
    ),
    cpu=_cpu(
        "sin",
        0.846,
        "special values measured on neon: sin(+-inf) = NaN, sin(NaN) = NaN, sin(-0) = -0, sin(1e-40) = 1e-40; "
        "the bound holds on the whole sweep, large arguments included (sin(1e9) = 0.5458)",
    ),
)
@numerics(Numerics.FAST)
@operation
def sin[F: fp](x: F) -> F:
    """Approximate sine, the fast form of `krn.math.sin`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.sin(x)


@sin.specialize(target=CPU)
@sin.specialize(target=Apple)
@sin.specialize(target=NV)
def _sin_of_a_half(x: f16 | bf16):
    """The fast sine of a half: the fast f32 form, rounded once."""
    return sin(x.to(f32)).to(x.dtype)


@Unary
@Fast(
    nv=Approximation(
        accuracy="measured: |error| <= 4.04e-7 on [-pi, pi], 7.09e-7 on [-2*pi, 2*pi], exhaustive over float32 on "
        "sm_86, sm_89 and sm_120a (identical on all three), 2026-11-09; NVIDIA's figures, which the measured errors "
        "are larger than: 2**-21.41 on [-pi, pi] for __cosf (CUDA Programming Guide), 2**-20.5 on [-2*pi, 2*pi] "
        "(PTX ISA 9.5, cos.approx.f32) and 2**-14.7 on [-100*pi, 100*pi]; beyond that the error is unbounded and "
        "unmeasured, so use krn.math.cos for large arguments; no ulp bound near zeros, special values: "
        f"{CUDA_UNMEASURED}; {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: Metal's fast cos (air.fast_cos.f32). Exhaustive over float32 with |x| < 2: at most 2.55 ULP. "
        "Sampled on apple_m4: cos(2) within 0.3 ULP and cos(1e5) within 0.13 ULP; not measured beyond 1e5. "
        "Special values measured on apple_m4: cos(+-inf) = 0 and cos(NaN) = 0 (not NaN); "
        f"{METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        sample="exhaustive float32 patterns with |x| < 2, apple_m4, 2026-11-13; larger |x| sampled",
    ),
    cpu=_cpu(
        "cos",
        0.846,
        "special values measured on neon: cos(+-inf) = NaN, cos(NaN) = NaN, cos(0) = 1; the bound holds on the whole "
        "sweep, large arguments included (cos(1e9) = 0.8379)",
    ),
)
@numerics(Numerics.FAST)
@operation
def cos[F: fp](x: F) -> F:
    """Approximate cosine, the fast form of `krn.math.cos`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.cos(x)


@cos.specialize(target=CPU)
@cos.specialize(target=Apple)
@cos.specialize(target=NV)
def _cos_of_a_half(x: f16 | bf16):
    """The fast cosine of a half: the fast f32 form, rounded once."""
    return cos(x.to(f32)).to(x.dtype)


@Fast(
    nv=Approximation(
        accuracy="CUDA: composition sin(x) * (1 / cos(x)), no fixed ulp bound on finite x away from the poles, special "
        "values: the CUDA guide states no special-value rule for __tanf; overflow, underflow, NaN and infinity follow "
        f"from its composition and are unmeasured here (needs CUDA run); {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: the precise air.tan form (Metal's air.fast_* forms are not used), special values: "
        "measured on apple_m4: tan(+-inf) and tan(NaN) are NaN; tan(-0) = -0; underflow: "
        "tan(1e-40) = 1e-40, so a subnormal input passes through; no overflow is measured away from the poles, which "
        "the domain excludes. Measured on apple_m4 over every finite float32 with a finite normal result: at most 4.91 "
        f"ULP (4.19 ULP for |x| < 2; the worst, 4.90 ULP, at x = -857459); {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=4.91,
        sample="exhaustive float32 patterns with a finite normal result, apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "tan",
        1.27,
        "0.738 on neon and 1.269 on avx2; "
        "special values measured on neon: tan(+-inf) = NaN, tan(NaN) = NaN, tan(-0) = -0, tan(1e-40) = 1e-40",
    ),
)
@numerics(Numerics.FAST)
@operation
def tan[F: fp](x: F) -> F:
    """Approximate tangent, the fast form of `krn.math.tan`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.tan(x)


@Unary
@Fast(
    nv=Approximation(
        accuracy="CUDA: relative error <= 2**-11 on all finite x; normal results (<= 8193 ulp), special values: the "
        "CUDA guide states that subnormal results are not flushed to zero even under -ftz=true; overflow, infinity and "
        f"NaN are unmeasured here (needs CUDA run); {CUDA_SOURCE}",
        relaxation=CUDA_KEEPS,
    ),
    apple=Approximation(
        accuracy="Apple: native fast tanh unusable on apple: precise form used (Metal's air.fast_tanh returns NaN at "
        "tanh(1e5) and is 1e-3 off relative at 1e-5 on apple_m4), special values: measured on "
        "apple_m4: tanh(inf) = 1 and tanh(1000) = 1; tanh(-inf) = -1 and tanh(-1000) = -1; tanh(-0) = -0; "
        "tanh(NaN) is NaN; a subnormal input passes through (tanh(1e-40) = 1e-40); "
        f"{METAL_SOURCE}",
        relaxation=METAL_FLUSH,
    ),
    cpu=_cpu(
        "tanh",
        2.14,
        "0.681 on neon and 2.136 on avx2; "
        "special values measured on neon: tanh(+-inf) = +-1, tanh(+-1000) = +-1, tanh(-0) = -0, tanh(NaN) is NaN, "
        "tanh(1e-40) = 1e-40",
    ),
)
@numerics(Numerics.FAST)
@operation
def tanh[F: fp](x: F) -> F:
    """Approximate hyperbolic tangent, the fast form of `krn.math.tanh`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: Apple from apple_m1: Apple7.

    """
    return strict.tanh(x)


@overload
def pow[F: fp](x: F, y: F | float) -> F: ...


@overload
def pow[F: fp, D: Rank](x: Tile[F, D], y: Tile[F, D] | F | float) -> Tile[F, D]: ...


@overload
def pow[F: fp, D: Rank](x: Tensor[F, D], y: Tensor[F, D] | F | float) -> Tensor[F, D]: ...


@overload
def pow[F: fp, D: Rank](x: F, y: Tile[F, D]) -> Tile[F, D]: ...


@overload
def pow[F: fp, D: Rank](x: F, y: Tensor[F, D]) -> Tensor[F, D]: ...


@overload
def pow[F: fp, D: Rank, U: Rank](x: Tile[F, D], y: Tile[F, U]) -> Tile[F]: ...


@overload
def pow[F: fp, D: Rank, U: Rank](x: Tensor[F, D], y: Tensor[F, U]) -> Tensor[F]: ...


@overload
def pow[F: fp, D: Rank, U: Rank](x: Tile[F, D], y: Tile[F, U] | Tensor[F, U] | F | float) -> Tile[F]: ...


@overload
def pow[F: fp, D: Rank, U: Rank](x: Tensor[F, D], y: Tile[F, U] | Tensor[F, U] | F | float) -> Tensor[F]: ...


@Fast(
    nv=Approximation(
        accuracy="CUDA: composition exp2(y * log2(x)), no fixed ulp bound on x > 0, special values: the CUDA guide "
        "states no special-value rule for __powf; overflow, underflow, NaN and infinity follow from its composition "
        "and "
        f"are unmeasured here (needs CUDA run); {CUDA_SOURCE}",
        relaxation=CUDA_FLUSH,
    ),
    apple=Approximation(
        accuracy="Apple: the precise air.pow form (not Metal's air.fast_*), special values: measured on "
        "apple_m4: pow(0, inf) = 0; pow(inf, 2) = inf; pow(-2, 3) = -8; pow(1e-40, 1e-40) = 1; "
        "pow(0, 0) = 1 and pow(inf, 0) = 1; pow(-inf, inf) = inf; pow(NaN, 2) = NaN; overflow: pow(10, 39) = inf; "
        "underflow: a subnormal base reads as 0 (pow(1e-40, 3) = 0), pow(2, -200) = 0, and a subnormal result flushes "
        "to zero (pow(2, -140) = 0, where IEEE gives 7.17e-43). Measured on apple_m4 over a seeded sample of 2**26 "
        f"operand pairs (base 2**-20..2**20, exponent -30..30): at most 1.58 ULP; {METAL_SOURCE}",
        relaxation=METAL_FLUSH,
        ulp=1.58,
        sample="seeded sample of 2**26 operand pairs (base 2**-20..2**20, exponent -30..30), apple_m4, 2026-11-13",
    ),
    cpu=_cpu(
        "pow",
        0.513,
        "special values measured on neon: pow(0, inf) = 0, pow(inf, 2) = inf, pow(-2, 3) = -8, pow(1e-40, 1e-40) = 1, "
        "pow(0, 0) = 1, pow(inf, 0) = 1, pow(NaN, 2) = NaN, pow(10, 39) = inf; a subnormal result is kept "
        "(pow(2, -140) = 7.17e-43)",
    ),
)
@numerics(Numerics.FAST)
@operation
def pow[F: fp](
    x: F | Tile[F] | Tensor[F],
    y: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """Approximate power x to the y, the fast form of `krn.math.pow`.

    Supported on (generated):
        NVIDIA: sm_80+ native (f16 refused; f64 refused)
        Apple: apple_m1+ native (f16 refused; f64 refused)
        AMD: gfx942+ refused (no HIP lowering of this approximate function has been verified...)
        CPU: no backend yet
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    return strict.pow(x, y)


__all__ = [
    "cos",
    "div",
    "exp",
    "exp2",
    "exp10",
    "log",
    "log2",
    "log10",
    "pow",
    "recip",
    "rsqrt",
    "sin",
    "sqrt",
    "tan",
    "tanh",
]
