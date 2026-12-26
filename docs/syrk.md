# Symmetric rank-k updates

For a real matrix X of shape (n, k), `krn.la.syrk` returns a new n by n
FP32 matrix. The input and optional addend stay on their device.

```python
import krn
from krn import T, la
from krn.types import MXFP4, NVFP4

with krn.trace(specializations=True) as run:
    result = la.syrk(
        x,
        c,
        alpha=1.0,
        beta=0.5,
        diagonal_shift=0.125,
        compute=T.f16,
        correction=T.f16,
        target_error=1e-5,
        symmetry="lower",
    )
decision = run.decision("syrk")
print(decision.algorithm, dict(decision.parameters))
```

The formula is **α XXᵀ + β C + γ I**. `diagonal_shift` is γ.
`symmetry="lower"` reads only the lower triangle of C. Use `"upper"`
to read the upper one. The result mirrors the selected triangle
exactly. It never reads the other half. Omit C when β is zero.
Zero α skips the dot. Coefficients are FP32.

## Where it helps

- With samples in the columns, center each row first and use
  `alpha=1/(k-1)` for sample covariance. Add the shift once after the last
  batch. For a running estimate with changing means, include the
  between-batch mean correction.
- For a regularized least-squares normal matrix use `la.syrk(a.T, diagonal_shift=lam)`.
  Forming a Gram matrix squares the spectral condition number for full column
  rank. Use QR or SVD for ill-conditioned data when the solve matters.
- A blocked Cholesky trailing update uses `la.syrk(panel, trailing, alpha=-1, beta=1)`.
  The Gram matrix can be rank deficient. Check factorization residuals and
  the smallest pivots separately from entrywise error.

## Arithmetic and storage

A plain input carries its storage dtype. Specify that dtype only to check
the declaration. Plain FP8 E4M3FN, FP8 E5M2, FP16, BF16 and FP32 values
are supported. `compute` rounds each input to that precision. With
`correction` the row kernel reconstructs
`round_compute(x) + round_correction(x - round_compute(x))` before FP32
fused multiply-add. This is operand rounding with FP32 arithmetic.
The input must still contain the detail being recovered. Choose a lower
compute precision explicitly when requesting residuals.

The row kernel evaluates one dot per triangular entry. Packed rows use
a fast path for aligned runs of 16 entries. It validates keys and row
lengths on the device and skips disjoint intervals. The staged path
matches shifted blocks by column. When a fast path fails its checks,
krn merges ordered rows after trimming trailing zeros. Repeated
or unordered columns take a pairwise match. CSR, ordered COO, ELL and
BSR work directly. Raw COO must be grouped by row and is checked by
`by_row()`. Use `coo(device, data, ordered=True)` to prepare once.

## Checking a tolerance

A finite, nonnegative `target_error` bounds the maximum absolute
difference from a device reference. The reference uses X as supplied,
the selected triangle of C and the FP32 coefficients. It accumulates
in compensated FP64 where available and compensated FP32 on GPUs
without FP64, including M4 Pro. Both carry lost product and sum terms
through the affine update. This check includes
conversion inside SYRK. It cannot recover input bits lost before the
call. Both references have finite precision, especially for cancellation,
overflow and subnormals. A pass gives no guarantee about a later solve.
For instance, a row [2³⁰, 1] and a subtraction of 2⁶⁰ now retain the
one. A row [2⁵⁵, 2²⁷, 1] followed by subtracting 2¹¹⁰ and 2⁵⁴ can
still lose the one in the compensation term. Exact certification for
arbitrary exponent ranges would need a stronger reference.

The verifier checks both entries of each symmetric pair. With inferred
precision it replaces only pairs outside the budget, rounding their
reference to FP32 once. It checks the remaining error after rounding.
Setting `storage`, `compute` or `correction` pins the arithmetic. A
nonfinite difference or final miss raises `ArithmeticError`. For example,
the squared length of [4096, 1, 1] is 16,777,218. An ordinary FP32
sum can lose both ones, but the result is representable. For [4096, 1],
the correct value 16,777,217 falls between FP32 values and a zero
tolerance must fail.

```python
with krn.trace() as run:
    gram = la.syrk(x, target_error=1e-5)
(event,) = run.select(krn.Watch(kind="verification")).events
check = event.verification
print(check.reference, check.limit, check.initial, check.final, check.passed)
```

Every checked call synchronizes. Omit the target to skip the verification, and time checked calls apart.

## Reusing scaled rows

When compressed rows stay fixed, make the conversion explicit.

```python
from krn import la
from krn.types import MXFP4

with krn.trace() as run:
    a = la.ScaledRows.pack(rows, storage=MXFP4, scaling="cover")
    b = la.ScaledRows.pack(other_rows, storage=MXFP4, scaling="cover")
    gram = la.syrk(a)
    product = a @ b.T
pack_plans = run.decisions("pack")
product_plan = run.decision("matmul")
```

Pass compressed rows or COO on a GPU with the matching native warp
instruction. Use the same format on both sides, MXFP4, NVFP4 or
MXFP8, with equal inner dimensions. `la.FP4Rows` aliases `la.ScaledRows`. The
transpose is a view. `a @ a.T` shares the triangular kernel with
`la.syrk(a)`. Separate snapshots take the rectangular path.
SYRK still accepts C, α, β, the shift and the triangle selection.
A snapshot owns its codes and scales. Repack after source edits.
For a strict `target_error`, pass the original rows to SYRK.

Round each dimension up to 64. Per padded row and 64 columns,
MXFP4 uses 32 bytes of codes and two of scales, NVFP4 uses 32 and
four, and MXFP8 uses 64 and two. Each 32-column MXFP8 group is
a separate panel for the matrix instruction.
Absent positions occupy zero-filled slots, so packed rows are a buffer to compute with and not a compressed store.
`scaling="cover"` takes power-of-two scales, which keep inputs exact that the format can represent.
