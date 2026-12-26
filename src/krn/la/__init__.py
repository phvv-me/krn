from .. import math
from ..frontend.kernel import kernel
from ..frontend.memory import Tile, arange
from ..ops.candidates import Compute, Epilogue, ProductOptions
from ..ops.product.call import explain_matmul, matmul, spmm
from ..ops.product.plan import MatmulPlan, plan_matmul
from ..ops.product.scaled_rows import ScaledRows
from ..ops.product.scaled_rows import ScaledRows as FP4Rows
from ..ops.product.sparse import spmv
from ..ops.product.syrk import syrk
from ..types.numbers.floating import f32, fp
from ..types.numbers.scalar import L
from .lines import Statistic, normalize_rows, origin, unit
from .lines.functions import log_softmax, normalize, softmax
from .lines.vector_norm import norm
from .sparse import N2M4, NM, Coo, Rows


@kernel
def tril_half_diagonal(a: Tile[f32, L[2]]) -> Tile[f32, L[2]]:
    """The lower triangle of A with the diagonal halved: the Phi operator of the Cholesky adjoint."""
    rows = arange(a.shape[0], 0, rank=2)
    cols = arange(a.shape[1], 1, rank=2)
    return math.where(rows > cols, a, math.where(rows >= cols, a * 0.5, 0.0))


@kernel
def tile_matmul(a: Tile[f32, L[2]], b: Tile[f32, L[2]]) -> Tile[f32, L[2]]:
    """a @ b for two float32 matrix tiles, NumPy's matmul on matrices."""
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
    """The dot product of each row of a with the same row of b, NumPy's vecdot over the last axis."""
    return (a * b).sum(axis=1)


__all__ = [
    "N2M4",
    "NM",
    "Compute",
    "Coo",
    "Epilogue",
    "FP4Rows",
    "MatmulPlan",
    "ProductOptions",
    "Rows",
    "ScaledRows",
    "Statistic",
    "explain_matmul",
    "log_softmax",
    "matmul",
    "matvec",
    "norm",
    "normalize",
    "normalize_rows",
    "origin",
    "plan_matmul",
    "softmax",
    "spmm",
    "spmv",
    "syrk",
    "tile_matmul",
    "tril_half_diagonal",
    "unit",
    "vecdot",
    "vecmat",
]
