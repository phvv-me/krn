# Factor and solve a tile

Cholesky factorization and the triangular solve of a tile translate the linked references into a proposed krn contract, for tiles that fit one thread block.

:::caution[Planned reference]
This desired API is not runnable yet. Syntax and mathematical fixtures can be checked independently; compilation, type-checking, device support and performance remain unverified.
:::

```python
from krn import Const, Matrix, Tile, arange, block, kernel
from krn import types as T
from krn.math import where


@kernel
def cholesky(a: Tile[T.f32, T.L[2]]) -> Tile[T.f32, T.L[2]]:
    n = a.shape[0]
    rows = arange(n, 0, rank=2)
    cols = arange(n, 1, rank=2)
    work = a
    for k in range(n):
        column = where(cols == k, work, 0.0).sum(axis=1, keepdims=True)
        diagonal = where(rows == k, column, 0.0).sum(axis=0, keepdims=True)
        # The refusal the contract needs: a named error when diagonal <= 0. No tile operation can raise it yet.
        root = diagonal.sqrt()
        scaled = where(rows > k, column / root, where(rows == k, root, 0.0))
        trailing = where(rows > k, where(cols > k, work - scaled * scaled.transpose(), work), work)
        work = where(cols == k, scaled, trailing)
    return where(rows >= cols, work, 0.0)


@kernel
def solve_triangular(
    factor: Tile[T.f32, T.L[2]], b: Tile[T.f32, T.L[2]], *, transpose: Const[T.u1] = False
) -> Tile[T.f32, T.L[2]]:
    n = factor.shape[0]
    tri = factor.transpose() if transpose else factor
    rows = arange(n, 0, rank=2)
    cols = arange(n, 1, rank=2)
    x = b
    for step in range(n):
        k = n - 1 - step if transpose else step
        column = where(cols == k, tri, 0.0).sum(axis=1, keepdims=True)
        diagonal = where(rows == k, column, 0.0).sum(axis=0, keepdims=True)
        # The refusal the contract needs: a named error when diagonal == 0.
        solved = where(rows == k, x, 0.0).sum(axis=0, keepdims=True) / diagonal
        away = rows < k if transpose else rows > k
        x = where(rows == k, solved, where(away, x - column * solved, x))
    return x
```

`cholesky` and `solve_triangular` are the same masked sweep: each step reads one column and one row of the tile as masked sums, then updates the trailing block by a masked outer product. `solve_triangular` takes its literal flag from the caller, so `transpose=True` is written in the kernel that calls it.

## Expected result

- Input: A = [[4, 2], [2, 3]]. Output: L = [[2, 0], [1, sqrt(2)]].
- Input: L = [[2, 0], [1, 1]] and b = [2, 3]. Output: x = [1, 2] forward; with `transpose=True`, L^T x = b gives x = [-0.5, 3].
- Input: A = [[1, 0], [0, -1]]. Output: a named refusal at the completion boundary, naming `cholesky` and the pivot, before any result is read.
- Input: L with a zero diagonal entry. Output: a named refusal naming `solve_triangular`.

## Cases to preserve

- Sizes 1, 5, 7, 13 and 32 agree with `numpy.linalg.cholesky` in float64 (scratch prototype, Apple M4 Pro, float32: largest absolute error 9e-7 at size 32). A matrix with eigenvalues from 1 to 1e-4 (condition 1e4, size 24) factors with error 8e-7 and reconstructs `L L^T` to 1.5e-8.
- Forward and transpose solves agree with `numpy.linalg.solve` in float64 at sizes 1, 5, 13 and 32 with 1 to 7 right-hand sides (relative error at most 2e-7).
- Only the lower triangle of the input is read, and the strict upper triangle of the result is zero.
- A non-SPD input is refused by name; it is never a NaN that the caller reads as a result.
- The tile is at most one thread block, 32 by 32 in the planned admission.

## Hardware specialization

- The masks and reductions are portable tile operations; the refusal is raised at the same completion boundary as the LU pivot diagnostic of `#la-basic-lu`.
- On NVIDIA a block Cholesky and a block triangular solve from cuSolverDx may serve tiles in shared memory where the block size is admitted; the portable sweep stays the reference on every target.

See [specialization](https://krn.dev/language/specialization/) for automatic choices, explicit constraints and admission checks.

## Sources

- [NumPy linalg.cholesky](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html)
- [SciPy solve_triangular](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_triangular.html)

Implementation prerequisites: `la-basic-cholesky`, `trsm-contract`, `la-basic-trsm-work`.
