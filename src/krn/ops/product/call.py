from collections.abc import Callable
from time import perf_counter_ns
from typing import overload

from ... import tracing
from ..._internals.dataclass import value
from ...errors import TargetError
from ...frontend.memory import Matrix, Tensor
from ...la.sparse import N2M4, NM, Rows
from ...layout import product_shape
from ...runtime.api import Stream
from ...runtime.settings import retained
from ...types.numbers.floating import f32, f64, fp, product_type
from ..candidates import Compute, Declined, NoCandidate, Operands, Precision, Problem
from ..held import chosen, held_when
from .arguments import call_place, operand, plane, widened
from .kernels import matmul_tiles
from .multiplied import multiplied, no_body
from .packed import packed, structured
from .stacks import stacks


@value
class MatmulPlan:
    """Reuse one product's buffers and stream. Calls read current contents and return the same output."""

    out: Matrix
    algorithm: str
    run: Callable[[], None]

    def __call__(self) -> Matrix:
        self.run()
        return self.out


@overload
def spmm[A: fp, X: fp](matrix: Rows[A] | NM[A, N2M4], x: Matrix[X], *, out: None = None) -> Matrix[fp]: ...
@overload
def spmm[A: fp, X: fp, Y: fp](matrix: Rows[A] | NM[A, N2M4], x: Matrix[X], *, out: Matrix[Y]) -> Matrix[Y]: ...
def spmm(matrix: Rows | NM, x: Matrix, *, out: Matrix | None = None) -> Matrix:
    """matrix @ x for a sparse matrix of any format or a 2:4 `NM` matrix, and a dense matrix.
    The result goes into `out` when it is given. The 2:4 product writes f32, whatever its operands."""
    return _packed(matrix, x, out)


def _packed(matrix: Rows | NM, x: Matrix, out: Matrix | None) -> Matrix:
    if isinstance(matrix, NM):
        return structured(matrix, x, out)
    return packed(matrix, x) if out is None else packed(matrix, x, out=out)


def product(a: Tensor | Rows | NM, b: Tensor | Rows, out: Tensor | None = None) -> Tensor:
    """Python @ on device operands, into `out` when it is given."""
    if not isinstance(b, Tensor):
        raise TypeError("the right operand of @ is a dense tensor")
    if isinstance(a, Tensor):
        if not plane(a) or not plane(b):
            raise TypeError("dense @ requires two matrices")
        return matmul(a, b) if out is None else matmul(a, b, out=out)
    if plane(b) and (out is None or plane(out)):
        return _packed(a, b, out)
    if len(b.shape) != 1:
        raise TypeError("a sparse matrix multiplies a matrix or a vector")
    column = _packed(a, b.reshape(b.shape[0], 1), None if out is None else out.reshape(out.shape[0], 1))
    return column.reshape(column.shape[0]) if out is None else out


def _problem(operands: Operands, precision: Compute) -> Problem:
    """The product as its rules read it, an emulated one refused by name where the target or the types do not run it."""
    a, b, out = operands.a, operands.b, operands.out
    problem = Problem((a.dtype, b.dtype, out.dtype), (a.shape[0], b.shape[1], a.shape[1]), precision)
    target = out.device.target
    if precision is Compute.EMULATED and not (target.fp64_emulation and problem.dtypes == (f64, f64, f64)):
        raise TargetError(
            "matmul precision=emulated",
            target.arch,
            "FP64 emulation multiplies float64 matrices on an NVIDIA tensor-core device (Ampere, sm_80, or newer)",
            'use precision="exact"',
        )
    return problem


@overload
def matmul[S: fp](
    a: Matrix[S], b: Matrix[S], *, precision: Precision = Compute.EXACT, out: None = None
) -> Matrix[S]: ...
@overload
def matmul[A: fp, B: fp](
    a: Matrix[A], b: Matrix[B], *, precision: Precision = Compute.EXACT, out: None = None
) -> Matrix[fp]: ...
@overload
def matmul[A: fp, B: fp, Y: fp](
    a: Matrix[A], b: Matrix[B], *, precision: Precision = Compute.EXACT, out: Matrix[Y]
) -> Matrix[Y]: ...
@overload
def matmul[S: fp](a: Tensor[S], b: Tensor[S], *, out: None = None) -> Tensor[S]: ...
@overload
def matmul[S: fp, Y: fp](a: Tensor[S], b: Tensor[S], *, out: Tensor[Y]) -> Tensor[Y]: ...
@overload
def matmul[A: fp](a: Rows[A] | NM[A, N2M4], b: Tensor, *, out: None = None) -> Tensor[fp]: ...
@overload
def matmul[A: fp, Y: fp](a: Rows[A] | NM[A, N2M4], b: Tensor, *, out: Tensor[Y]) -> Tensor[Y]: ...
@held_when(lambda a, b: isinstance(a, Tensor) and isinstance(b, Tensor))
@retained
def matmul(
    a: Tensor | Rows | NM, b: Tensor, *, precision: Precision = Compute.EXACT, out: Tensor | None = None
) -> Tensor:
    """a @ b, enqueued on the current stream.

    Allocates `out` when it is not given, in the type that holds both inputs (the type itself for two equal ones). Two
    stacks, tensors of more than two axes with the same leading ones, multiply matrix by matrix. A sparse operand
    takes the route `@` does. `precision="emulated"` multiplies float64 matrices in cuBLASLt's fixed-point scheme."""
    precision = Compute(precision)
    dense = isinstance(a, Tensor) and isinstance(b, Tensor)
    if not dense or not (plane(a) and plane(b) and (out is None or plane(out))):
        if precision is not Compute.EXACT:
            raise TypeError("only a product of two dense matrices takes a precision")
        return stacks(a, b, out) if dense else product(a, b, out)
    start = perf_counter_ns()
    device, stream = call_place(a, b, out)
    operands = _operands(a, b, out, stream)
    problem = _problem(operands, precision)
    label = multiplied.label(operands, problem, stream) if tracing.active() else multiplied.own
    try:
        with chosen(start, "matmul", label, matmul_tiles, operands.out, (a, b)):
            multiplied(operands, problem, stream)
    except Declined as refused:
        raise no_body(refused, device.target) from refused
    return operands.out


def _operands(a: Matrix, b: Matrix, out: Matrix | None, stream: Stream) -> Operands:
    """The operands of a product as its bodies read them, the result made where none is given.

    An operand of a type no matrix unit multiplies as it is stored is widened to f16, and its product is held in
    f32."""
    device, shape = stream.device, product_shape(a, b, out)
    left, right = operand(a, device), operand(b, device)
    held_in = product_type(a.dtype, b.dtype) if left is a and right is b else f32
    return Operands(left, right, device._empty(held_in, shape[0], shape[1]) if out is None else out)


@retained
def plan_matmul(a: Matrix, b: Matrix, *, precision: Precision = Compute.EXACT, out: Matrix | None = None) -> MatmulPlan:
    """Prepare and run a product of two dense matrices once. Call the plan again after updating the same buffers, from
    one thread."""
    if not (isinstance(a, Tensor) and isinstance(b, Tensor) and plane(a) and plane(b)):
        raise TypeError("a plan multiplies two dense matrices; a sparse product replays by itself")
    device, stream = call_place(a, b, out)
    if widened(a.dtype, device.target) or widened(b.dtype, device.target):
        raise NoCandidate(f"a plan multiplies its operands as they are stored, and {a.dtype} by {b.dtype} widens first")
    operands = _operands(a, b, out, stream)
    try:
        run, algorithm = multiplied.plan(operands, _problem(operands, Compute(precision)), stream)
    except Declined as refused:
        raise no_body(refused, device.target) from refused
    return MatmulPlan(out=operands.out, algorithm=algorithm, run=run)
