from ..frontend.memory import Tile, arange
from ..types.numbers.floating import f32, fp
from ..types.numbers.scalar import L

# isort: split
from ..frontend.kernel import kernel
from .lines import Statistic, log_softmax, norm, normalize, normalize_rows, origin, softmax, unit
from .sparse import N2M4, NM, Coo, Rows


@kernel
def tril_half_diagonal(a: Tile[f32, L[2]]) -> Tile[f32, L[2]]:
    """The lower triangle of A with the diagonal halved: the Phi operator of the Cholesky adjoint."""
    rows = arange(a.shape[0], 0, rank=2)
    cols = arange(a.shape[1], 1, rank=2)
    return a.where(rows > cols, (a * 0.5).where(rows >= cols, 0.0))


@kernel
def matmul(a: Tile[f32, L[2]], b: Tile[f32, L[2]]) -> Tile[f32, L[2]]:
    """a @ b for two float32 matrix tiles, NumPy's matmul on matrices.

    Float16 and bfloat16 operands take `@` directly, which returns float32; float64 tiles are refused by `@` until
    its accumulator admits float64."""
    return a @ b


@kernel
def matvec[F: fp](a: Tile[F, L[2]], x: Tile[F, L[1]]) -> Tile[F, L[1]]:
    """a @ x for a matrix tile and a vector tile, NumPy's matvec: each row times x, summed in its type."""
    return (a * x).sum(axis=1)


@kernel
def vecmat[F: fp](x: Tile[F, L[1]], a: Tile[F, L[2]]) -> Tile[F, L[1]]:
    """x @ a for a vector tile and a matrix tile, NumPy's vecmat: each column times x, summed in its type."""
    return (a.transpose() * x).sum(axis=1)


@kernel
def vecdot[F: fp](a: Tile[F, L[2]], b: Tile[F, L[2]]) -> Tile[F, L[1]]:
    """The dot product of each row of a with the same row of b, NumPy's vecdot over the last axis.

    It sums in the operand type, and the conjugation of a is the identity, since every operand here is real."""
    return (a * b).sum(axis=1)


__all__ = [
    "N2M4",
    "NM",
    "Coo",
    "Rows",
    "Statistic",
    "log_softmax",
    "matmul",
    "matvec",
    "norm",
    "normalize",
    "normalize_rows",
    "origin",
    "softmax",
    "tril_half_diagonal",
    "unit",
    "vecdot",
    "vecmat",
]
