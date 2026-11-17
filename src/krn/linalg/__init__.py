"""Dense linear algebra on tiles, the building blocks of blocked factorizations.

`tril_half_diagonal` runs inside a kernel on a tile of any shape, from masks built with `arange` and `where`. The
Cholesky factor and the triangular solve are not here yet: each must refuse a non-positive pivot or a zero diagonal by
name, and a tile operation has no such refusal today, so they are planned in roadmap/11-solvers/linalg.md rather than
shipped as silent NaN.

Sparse formats and their builders are the submodules `krn.linalg.sparse` and `krn.linalg.sparse_build`.
"""

from krn.frontend.memory import Tile, arange
from krn.types.numbers.floating import f32, fp
from krn.types.numbers.scalar import L

# isort: split
# The kernel decorator loads the runtime, which must find the tile types above already defined, or the import cycles.
from krn.frontend.kernel import kernel


@kernel
def tril_half_diagonal(a: Tile[f32, L[2]]) -> Tile[f32, L[2]]:
    """The lower triangle of A with the diagonal halved: the Phi operator of the Cholesky adjoint."""
    rows = arange(a.shape[0], 0, rank=2)
    cols = arange(a.shape[1], 1, rank=2)
    return a.where(rows > cols, (a * 0.5).where(rows >= cols, 0.0))


@kernel
def matmul(a: Tile[f32, L[2]], b: Tile[f32, L[2]]) -> Tile[f32, L[2]]:
    """a @ b for two float32 matrix tiles: NumPy's matmul on matrices. Float16 and bfloat16 operands take `@` directly,
    which returns float32; float64 tiles are refused by `@` until its accumulator admits float64."""
    return a @ b


@kernel
def matvec[F: fp](a: Tile[F, L[2]], x: Tile[F, L[1]]) -> Tile[F, L[1]]:
    """a @ x for a matrix tile and a vector tile: each row times x, summed in the operand type. NumPy's matvec."""
    return (a * x).sum(axis=1)


@kernel
def vecmat[F: fp](x: Tile[F, L[1]], a: Tile[F, L[2]]) -> Tile[F, L[1]]:
    """x @ a for a vector tile and a matrix tile: each column times x, summed in the operand type. NumPy's vecmat."""
    return (a.transpose() * x).sum(axis=1)


@kernel
def vecdot[F: fp](a: Tile[F, L[2]], b: Tile[F, L[2]]) -> Tile[F, L[1]]:
    """The dot product of each row of a with the same row of b, summed in the operand type. NumPy's vecdot over the last
    axis; the conjugation of a is the identity, since every operand here is real."""
    return (a * b).sum(axis=1)
