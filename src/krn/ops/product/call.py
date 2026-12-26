import sys
from collections.abc import Callable
from dataclasses import replace
from time import perf_counter_ns
from typing import cast, overload

from ... import tracing
from ...compiler.performance import warn_once
from ...compiler.resolve import OperationRequirement, Realized
from ...errors import CaptureError, PrecisionWarning, Span
from ...frontend.memory import Matrix, Tensor, Vector
from ...la.sparse import N2M4, NM, Coo, Rows
from ...layout import product_shape
from ...runtime.api import Device
from ...runtime.settings import retained
from ...structure import structure
from ...types.numbers.floating import fp
from ..candidates import (
    Compute,
    Declined,
    Epilogue,
    MatmulCandidate,
    Op,
    Operands,
    Precision,
    ProductOptions,
    RowCandidate,
    SpmmCandidate,
    SpmvCandidate,
)
from ..held import held, held_when
from .arguments import call_device, call_place, matmul_problem, operand, plane, read_types, refuse_bias
from .dispatcher import dispatcher
from .multiplied import multiplied, no_body
from .sparse import packed_spmm, row_problem, row_product, sparse_problem, spmv
from .stacks import stacks


def _operands(a: Matrix, b: Matrix, bias: Vector | None, out: Matrix | None, device: Device) -> Operands:
    """The operands of a product as its bodies read them, the result made on `device` where none is given.

    An operand of a type no matrix unit multiplies as it is stored is widened (`operand`)."""
    shape = product_shape(a, b, out)
    held_in = read_types(a, b, device.target)[2]
    left, right = operand(a, device), operand(b, device)
    result = out if out is not None else device._empty(held_in, shape[0], shape[1])
    refuse_bias(bias, result)
    return Operands(left, right, result, bias)


def _warn_reduced_accumulation(precision: Compute, arch: str, caller: Span) -> None:
    """Once per call site, operation (with its precision) and target; the caller's span is the call site."""
    warn_once(
        f"matmul precision={precision}",
        arch,
        "reduced-accumulation",
        "explicit library precision; TF32 truncates input mantissas; split schemes change intermediate arithmetic; "
        "no uniform ulp bound; use precision=Compute.STRICT for full f32 inputs and accumulation",
        PrecisionWarning,
        caller,
    )


@retained
def explain_matmul(
    a: Tensor | Rows | Coo | NM,
    b: Tensor | Rows,
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    out: Tensor | None = None,
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Realized:
    """Explain operand storage, eligibility, priority and guarantees without launching."""
    if not isinstance(b, Tensor | Rows):
        raise TypeError("right operand must provide dense storage or row iteration")
    sparse = isinstance(a, Rows | Coo | NM) or isinstance(b, Rows)
    if sparse and (Compute(precision), epilogue, requirement) != (Compute.EXACT, Epilogue.NONE, None):
        raise TypeError("sparse products take no precision, epilogue or requirement override")
    if isinstance(b, Rows):
        problem = row_problem(a, b, out, options)
        dispatch = dispatcher(b.values.device.target)
        result = dispatch.realized(RowCandidate, problem)
        return replace(
            result, decision=dispatch.decision(RowCandidate, problem, (structure(a), structure(b)), result.algorithm)
        )
    if isinstance(a, Rows | Coo | NM):
        device = call_device(a.values, b, out)
        op = Op.SPMV if len(b.shape) == 1 else Op.SPMM
        kind = SpmvCandidate if op is Op.SPMV else SpmmCandidate
        problem = sparse_problem(a, b, out, options, device.target, op)
        dispatch = dispatcher(device.target)
        result = dispatch.realized(kind, problem)
        return replace(
            result, decision=dispatch.decision(kind, problem, (structure(a), structure(b)), result.algorithm)
        )
    if not plane(a) or not plane(b):
        raise TypeError("dense @ requires two matrices")
    device = call_device(a, b, out)
    product_shape(a, b, out)
    left, right, held_in = read_types(a, b, device.target)
    dtypes = (left, right, held_in if out is None else out.dtype)
    problem = matmul_problem(
        a,
        b,
        dtypes,
        device.target,
        precision=Compute(precision),
        epilogue=epilogue,
        options=options,
        requirement=requirement,
    )
    dispatch = dispatcher(device.target)
    operands = Operands(a, b, a)
    bodies = multiplied.labels_for(operands, dispatch.resolved(problem), None)
    external = bodies[0] not in ("", multiplied.own)
    result = dispatch.named(problem, bodies[0]) if external else dispatch.realized(MatmulCandidate, problem)
    return replace(
        result,
        decision=dispatch.decision(
            MatmulCandidate,
            problem,
            (structure(a), structure(b)),
            result.algorithm,
            bodies,
            route="external" if external else "call",
        ),
    )


packed_product = held(packed_spmm)


@overload
def spmm[A: fp, X: fp](
    matrix: Rows[A] | Coo[A] | NM[A, N2M4], x: Matrix[X], *, out: None = None, options: ProductOptions | None = None
) -> Matrix[fp]: ...
@overload
def spmm[A: fp, X: fp, Y: fp](
    matrix: Rows[A] | Coo[A] | NM[A, N2M4], x: Matrix[X], *, out: Matrix[Y], options: ProductOptions | None = None
) -> Matrix[Y]: ...
def spmm(
    matrix: Rows | Coo | NM, x: Matrix, *, out: Matrix | None = None, options: ProductOptions | None = None
) -> Matrix:
    """matrix @ x for a sparse matrix of any format or a 2:4 `NM` matrix, and a dense matrix.
    The result goes into `out` when it is given.

    It takes the route `@` does: its repeats replay and `krn.trace()` reads its decision. The 2:4 product writes f32,
    whatever its operands."""
    if not plane(x):
        raise TypeError("spmm multiplies a sparse matrix by a dense matrix; a vector takes spmv")
    return cast("Matrix", product(matrix, x, out, options))


def product(
    a: Tensor | Rows | Coo | NM, b: Tensor | Rows, out: Tensor | None = None, options: ProductOptions | None = None
) -> Tensor:
    """Python @ on device operands, into `out` when it is given.
    Trace selection separately from launch attempts."""
    given: dict[str, Tensor | ProductOptions] = {}
    if out is not None:
        given["out"] = out
    if options is not None:
        given["options"] = options
    if tracing.active():
        start = perf_counter_ns()
        try:
            plan = explain_matmul(a, b, out=out, options=options)
        except (CaptureError, LookupError, RuntimeError, TypeError, ValueError) as error:
            tracing.finish(start, "selection", "matmul", "", outcome="failed", reason=str(error))
        else:
            with tracing.scheduled(plan.decision):
                tracing.finish(
                    start,
                    "selection",
                    plan.operation,
                    plan.decision.target if plan.decision else "",
                    plan.algorithm,
                    decision=plan.decision,
                )
                return _route(a, b)(a, b, **given)
    return _route(a, b)(a, b, **given)


def _route(a: Tensor | Rows | Coo | NM, b: Tensor | Rows) -> Callable[..., Tensor]:
    """The function that multiplies operands of this storage; `out` and `options` are its keywords."""
    if not isinstance(b, Tensor):
        if isinstance(b, Rows):
            return row_product
        raise TypeError("right operand must provide dense storage or row iteration")
    if isinstance(a, Tensor):
        if not plane(a) or not plane(b):
            raise TypeError("dense @ requires two matrices")
        return matmul
    if plane(b):
        return packed_spmm if isinstance(a, NM) else packed_product
    if len(b.shape) == 1 and isinstance(a, Rows | Coo):
        return spmv
    raise TypeError("sparse @ requires a matrix or supported vector")


@overload
def matmul[S: fp](
    a: Matrix[S],
    b: Matrix[S],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector[S] | None = None,
    out: None = None,
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix[S]: ...
@overload
def matmul[A: fp, B: fp](
    a: Matrix[A],
    b: Matrix[B],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector[fp] | None = None,
    out: None = None,
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix[fp]: ...
@overload
def matmul[A: fp, B: fp, Y: fp](
    a: Matrix[A],
    b: Matrix[B],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector[Y] | None = None,
    out: Matrix[Y],
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix[Y]: ...
@overload
def matmul[S: fp](a: Tensor[S], b: Tensor[S], *, out: None = None) -> Tensor[S]: ...
@overload
def matmul[S: fp, Y: fp](a: Tensor[S], b: Tensor[S], *, out: Tensor[Y]) -> Tensor[Y]: ...
@overload
def matmul[A: fp](a: Rows[A] | Coo[A] | NM[A, N2M4], b: Tensor | Rows, *, out: None = None) -> Tensor[fp]: ...
@overload
def matmul[A: fp, Y: fp](a: Rows[A] | Coo[A] | NM[A, N2M4], b: Tensor | Rows, *, out: Tensor[Y]) -> Tensor[Y]: ...
@overload
def matmul[S: fp](a: Tensor[S], b: Rows, *, out: None = None) -> Tensor[fp]: ...
@overload
def matmul[S: fp, Y: fp](a: Tensor[S], b: Rows, *, out: Tensor[Y]) -> Tensor[Y]: ...
@held_when(lambda a, b: isinstance(a, Tensor) and isinstance(b, Tensor))
@retained
def matmul(
    a: Tensor | Rows | Coo | NM,
    b: Tensor | Rows,
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector | None = None,
    out: Tensor | None = None,
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Tensor:
    """a @ b with an optional fused epilogue, enqueued on the current stream.

    Allocates `out` when it is not given, in the type that holds both inputs (the type itself for two equal ones). Two
    stacks, tensors of more than two axes with the same leading ones, multiply matrix by matrix, with no epilogue or
    option, and so does a sparse operand, which takes the route `@` does."""
    precision = Compute(precision)
    if not (isinstance(a, Tensor) and isinstance(b, Tensor)):
        if (precision, epilogue, bias, requirement) != (Compute.EXACT, Epilogue.NONE, None, None):
            raise TypeError("a sparse matmul takes no precision, epilogue, bias or requirement")
        return product(a, b, out, options)
    if not (plane(a) and plane(b) and (out is None or plane(out))):
        if (precision, epilogue, bias, options, requirement) != (Compute.EXACT, Epilogue.NONE, None, None, None):
            raise TypeError("matmul of stacks takes no precision, epilogue, bias, options or requirement")
        return stacks(a, b, out)
    device, stream = call_place(a, b, bias, out)
    operands = _operands(a, b, bias, out, device)
    if precision.reduced:
        caller = sys._getframe(3)
        _warn_reduced_accumulation(precision, device.target.arch, Span(caller.f_code.co_filename, caller.f_lineno, 1))
    dtypes = (operands.a.dtype, operands.b.dtype, operands.out.dtype)
    problem = matmul_problem(
        operands.a,
        operands.b,
        dtypes,
        device.target,
        precision=precision,
        epilogue=epilogue,
        options=options,
        requirement=requirement,
    )
    try:
        multiplied(operands, dispatcher(device.target).resolved(problem), stream)
    except Declined as refused:
        raise no_body(refused, device.target) from refused
    return operands.out
