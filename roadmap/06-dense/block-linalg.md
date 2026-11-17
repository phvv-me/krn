## [ ] Block linear algebra {#block-linalg}
Gate: The dense routines of krn.linalg run once per small block of a tile, as block templates (`x.inv[4, 4]()`, `x.solve[4, 4](b)`), fused with the surrounding chain, with the same accuracy contract as the whole-matrix routine.
Depends: #block-map-typing #basic-linalg
Files: src/krn/frontend/blocks.py, src/krn/lib/, src/krn/_internals/nvvm/, tests/linalg/test_block_linalg.py

Small dense problems per block are common in physics, graphics, robotics and batched estimation: thousands of 3×3, 4×4 or 8×8 systems in one kernel. Each routine of #basic-linalg also registers as a block template, so `x.inv[4, 4]()` inverts every 4×4 block of the tile in registers or shared memory. A block larger than the target's budget is refused with the budget named, never moved to a library call silently. Accuracy and refusals follow the whole-matrix routine: singular blocks, non-positive Cholesky pivots and the residual tolerance are reported per block.

```python
@kernel
def invert(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    out[block.tile(16), slice(0, 64)] = x[block.tile(16), slice(0, 64)].inv[4, 4]()   # 64 independent 4x4 inverses
```

### [ ] Block factor templates {#block-la-factor}
Depends: #block-map-typing #la-basic-lu #la-basic-cholesky

**Do.** Register `lu[n, n]`, `cholesky[n, n]` and `inv[n, n]` as shape-keeping block templates, with `det[n, n]` as a reduction template. Each reuses the routine body of #la-basic-lu and #la-basic-cholesky, written over a `Tile[T, n, n]`.
- A singular or non-positive-definite block is reported in a per-block status tile, not raised for the whole launch.
- An explicit `strict=` form raises the first failing block, through #error-records.

**Needs.** The registry of #block-map-typing; the LU and Cholesky bodies from #basic-linalg; the error records of #errors.

**Deliver.** Templates, tests against numpy per block, and the status tile.

**Check.** `x.inv[4, 4]()` on 64 random well-conditioned f32 blocks matches `numpy.linalg.inv` per block within the residual bound of #la-basic-lu, on CPU, Metal and CUDA. Failure case: a singular block yields status `singular` at its index, and `strict=True` raises naming that block.

### [ ] Block solve {#block-la-solve}
Depends: #block-la-factor #la-basic-trsm

**Do.** Register `solve[n, n](b)`: it solves each block system `A_k x_k = b_k` through LU (or Cholesky with `assume="pos"`, Proposed), with `b` blocked conformably. Report a per-block residual on request.

**Needs.** #block-la-factor; the triangular solves of #la-basic-trsm.

**Deliver.** The template and its tests.

**Check.** 1000 random 3×3 systems solve to a relative residual under 1e-5 in f32 on every backend. Failure case: a `b` whose blocks do not conform raises a compile error naming both shapes.

### [ ] Block SVD and eigenvalues {#block-la-svd .research}
Depends: #block-la-factor

**Do.** Decide whether per-block `svd[n, n]` and symmetric `eigh[n, n]` (Jacobi sweeps for n ≤ 8) are worth building, by finding two concrete uses (for example per-patch PCA, or the polar factor for small rotations). If yes, register them with declared result types: `(U, S, Vt)` tiles, and eigenvalues plus vectors.

**Needs.** The Jacobi literature (one-sided Jacobi SVD); #block-la-factor; the owner's note that the use case is open.

**Deliver.** A short research note with the two uses, cost per block and accuracy against `numpy.linalg.svd`. If the verdict is yes, the templates and their tests follow.

**Check.** The note names the uses and a measured cost for 4×4 f32 blocks on the M4 Pro and the RTX 5080. Failure case: no concrete use found means the item is closed as "not now", with the note kept.
