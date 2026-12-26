from math import prod
from typing import TYPE_CHECKING, cast, overload

from ...facts.targets import NV, Target
from ...frontend.memory import Matrix, Tensor, Vector
from ...runtime.permission import check_write
from ...runtime.settings import retained
from ...runtime.words import has_vector_rows, word_access
from ...types import u32
from ...types.numbers.floating import bf16, f16, f32, fp, product_type
from ..candidates import (
    Op,
    Problem,
    ProductOptions,
    RowCandidate,
    RowOperands,
    SpmmCandidate,
    SpmmOperands,
    SpmvCandidate,
    SpmvOperands,
)
from .arguments import call_device, call_place
from .dispatcher import dispatcher

if TYPE_CHECKING:
    from ...la.sparse import NM, Coo, Rows


def _check_rows(matrix: Rows | Coo | NM) -> None:
    from ...la.sparse import Bsr

    if isinstance(matrix, Bsr):
        side = int(matrix.block)
        if side <= 0 or int(matrix.rows) % side or int(matrix.columns) % side:
            raise ValueError("BSR requires a positive block side dividing both dimensions")


def row_problem(a: Tensor | Rows | Coo | NM, b: Rows, out: Tensor | None, options: ProductOptions | None) -> Problem:
    """Describe a product with a row-iterable right operand."""
    from ...la.sparse import Rows

    _check_rows(b)
    if isinstance(a, Tensor):
        if len(a.shape) != 2 or not a.layout.contiguous or not a.layout.row_major:
            raise TypeError("a sparse right operand needs row-major or row-iterable left storage")
        rows, columns = a.shape
        x = a
    elif isinstance(a, Rows):
        _check_rows(a)
        rows, columns = int(a.rows), int(a.columns)
        x = a.values
    else:
        raise TypeError(f"{type(a).__name__} cannot iterate rows for a sparse right operand")
    device = call_device(x, b.values, out)
    if columns != int(b.rows) or (out is not None and out.shape != (rows, int(b.columns))):
        raise ValueError(f"incompatible row product {(rows, columns)} @ {(int(b.rows), int(b.columns))}")
    dtype = product_type(x.dtype, b.values.dtype)
    return Problem(
        Op.SPMM,
        (x.dtype, b.values.dtype, dtype if out is None else out.dtype),
        (rows, columns, prod(x.shape), int(b.columns)),
        options or ProductOptions.of(device.target),
        layout=f"{type(a).__name__}@{type(b).__name__}",
    )


@retained
def row_product(
    a: Tensor | Rows | Coo | NM, b: Rows, *, out: Matrix | None = None, options: ProductOptions | None = None
) -> Matrix:
    from ...la.sparse import Dense, Rows

    problem = row_problem(a, b, out, options)
    rows, columns, _, n = problem.shape
    if isinstance(a, Tensor):
        a = Dense(a.reshape(rows * columns), u32(rows), u32(columns))
    if not isinstance(a, Rows):
        raise TypeError("row product requires two row iterators")
    device, stream = call_place(a.values, b.values, out)
    result = out if out is not None else device._empty(cast(type[fp], problem.dtypes[-1]), rows, n)
    dispatcher(device.target).launch(RowCandidate, problem, RowOperands(a, b, result), stream)
    return result


def sparse_problem(
    matrix: Rows | Coo | NM, x: Tensor, out: Tensor | None, options: ProductOptions | None, target: Target, op: Op
) -> Problem:
    """Check logical dimensions using only declared metadata."""
    from ...la.sparse import N2M4, NM, Bsr, Csr, Ell, OrderedCoo
    from ...la.sparse.rows import common_rows, longest_row

    rows, columns = int(matrix.rows), int(matrix.columns)
    _check_rows(matrix)
    rank = 1 if op is Op.SPMV else 2
    if len(x.shape) != rank or x.shape[0] != columns:
        raise ValueError(f"{op} expected a rank-{rank} right operand with {columns} rows, got {x.shape}")
    if out is not None and out.shape != (rows, *x.shape[1:]):
        raise ValueError(f"{op} output must have shape {(rows, *x.shape[1:])}, got {out.shape}")
    if out is not None:
        check_write("out", out.permission, target.arch)
    if isinstance(matrix, NM) and (op is Op.SPMV or matrix.pattern is not N2M4):
        raise TypeError(f"{op} cannot read {matrix.pattern.__name__} storage")
    dtype = f32 if isinstance(matrix, NM) else product_type(matrix.values.dtype, x.dtype)
    return Problem(
        op,
        (matrix.values.dtype, x.dtype, out.dtype if out is not None else dtype),
        (rows, columns, prod(matrix.values.shape), *x.shape[1:]),
        options or ProductOptions.of(target),
        layout=type(matrix).__name__,
        block=int(matrix.block) if isinstance(matrix, Bsr) else 0,
        longest=0 if isinstance(matrix, NM) else longest_row(matrix),
        compute_units=x.device.adapter.limits.compute_units or 0,
        common_rows=1 if isinstance(matrix, NM) else common_rows(matrix),
        tile_side=int(matrix.tile_side) if isinstance(matrix, Bsr | Csr | Ell | OrderedCoo) else 0,
        unit_tiles=(
            isinstance(matrix, Bsr | Csr | Ell | OrderedCoo)
            and op is Op.SPMM
            and target.rules("spmm") == "apple_m4"
            and matrix.values.layout.unit_axis == 0
            and x.layout.unit_axis == 1
            and (out is None or out.layout.unit_axis == 1)
        ),
        rhs_words=word_access(x)
        if isinstance(target, NV)
        and isinstance(matrix, Csr | Ell | OrderedCoo)
        and op is Op.SPMM
        and x.dtype in (f16, bf16)
        else "",
        rhs_vectors=isinstance(target, NV)
        and isinstance(matrix, Bsr)
        and op is Op.SPMM
        and x.dtype in (f16, bf16, f32)
        and has_vector_rows(x)
        and (out is None or word_access(out) == "aligned"),
    )


@retained
def packed_spmm(
    matrix: Rows | Coo | NM, x: Matrix, *, out: Matrix | None = None, options: ProductOptions | None = None
) -> Matrix:
    """The launch of `spmm`: matrix @ x enqueued on the current stream, into `out` or a new matrix."""
    device, stream = call_place(matrix.values, x, out)
    problem = sparse_problem(matrix, x, out, options, device.target, Op.SPMM)
    result = out if out is not None else device._empty(cast(type[fp], problem.dtypes[-1]), int(matrix.rows), x.shape[1])
    dispatcher(device.target).launch(SpmmCandidate, problem, SpmmOperands(matrix, x, result), stream)
    return result


@overload
def spmv[A: fp, X: fp](
    matrix: Rows[A] | Coo[A], x: Vector[X], *, out: None = None, options: ProductOptions | None = None
) -> Vector[fp]: ...
@overload
def spmv[A: fp, X: fp, Y: fp](
    matrix: Rows[A] | Coo[A], x: Vector[X], *, out: Vector[Y], options: ProductOptions | None = None
) -> Vector[Y]: ...
@retained
def spmv(matrix: Rows | Coo, x: Vector, *, out: Vector | None = None, options: ProductOptions | None = None) -> Vector:
    """matrix @ x for a sparse matrix of any format, enqueued on the current stream. Allocates `out` when not given."""
    device, stream = call_place(matrix.values, x, out)
    problem = sparse_problem(matrix, x, out, options, device.target, Op.SPMV)
    result = out if out is not None else device._empty(cast(type[fp], problem.dtypes[-1]), int(matrix.rows))
    dispatcher(device.target).launch(SpmvCandidate, problem, SpmvOperands(matrix, x, result), stream)
    return result
