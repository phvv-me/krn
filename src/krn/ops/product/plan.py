from collections.abc import Callable
from typing import cast

from ... import tracing
from ..._internals.dataclass import value
from ...compiler.resolve import OperationRequirement
from ...frontend.memory import Matrix, Tensor, Vector
from ...la.sparse import NM, Coo, Rows
from ...layout import product_shape
from ...runtime.api import Device
from ...runtime.settings import retained
from ...structure import Decision, structure
from ...types.numbers.floating import fp, product_type
from ..candidates import (
    Compute,
    Declined,
    Epilogue,
    MatmulCandidate,
    NoCandidate,
    Op,
    Operands,
    Precision,
    ProductOptions,
    SpmmCandidate,
    SpmmOperands,
)
from .arguments import call_place, matmul_problem, plane, refuse_bias, widened
from .dispatcher import dispatcher
from .multiplied import multiplied, no_body
from .sparse import sparse_problem


@value
class MatmulPlan:
    """Reuse one product's buffers and stream. Calls read current contents and return the same output."""

    out: Tensor
    algorithm: str
    run: Callable[[], None]
    decision: Decision | None = None

    def __call__(self) -> Tensor:
        if tracing.active() and (decision := self.decision) is not None:
            start = tracing.perf_counter_ns()
            with tracing.scheduled(decision):
                try:
                    self.run()
                except Exception as error:
                    tracing.finish(
                        start,
                        "replay",
                        decision.operation,
                        decision.target,
                        self.algorithm,
                        "failed",
                        str(error),
                        decision,
                    )
                    raise
                tracing.finish(start, "replay", decision.operation, decision.target, self.algorithm, decision=decision)
        else:
            self.run()
        return self.out


def _operands(a: Matrix, b: Matrix, bias: Vector | None, out: Matrix | None, device: Device) -> Operands:
    """The operands of a plan as they are stored, the result made on `device` where none is given.

    Operands of a type no matrix unit multiplies as it is stored are refused: a plan holds no conversion."""
    if not (plane(a) and plane(b)):
        raise ValueError(f"plan_matmul requires two matrices, got {a.shape} and {b.shape}")
    shape = product_shape(a, b, out)
    if widened(a.dtype, device.target) or widened(b.dtype, device.target):
        raise NoCandidate(f"a plan multiplies its operands as they are stored, and {a.dtype} by {b.dtype} widens first")
    result = out if out is not None else device._empty(product_type(a.dtype, b.dtype), shape[0], shape[1])
    refuse_bias(bias, result)
    return Operands(a, b, result, bias)


@retained
def plan_matmul(
    a: Matrix | Rows | Coo | NM,
    b: Matrix,
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector | None = None,
    out: Matrix | None = None,
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> MatmulPlan:
    """Prepare and run a matrix product once. Call the plan again after updating the same buffers.

    A compressed left operand needs a dense right operand. A structured plan requires
    contiguous buffers at offset zero. Use one calling thread per plan.
    """
    if not isinstance(b, Tensor):
        raise TypeError("a matrix plan requires a dense right operand")
    if isinstance(a, Rows | Coo | NM):
        if (Compute(precision), epilogue, bias, requirement) != (Compute.EXACT, Epilogue.NONE, None, None):
            raise TypeError("sparse plans take no precision, epilogue, bias or requirement override")
        return _sparse_plan(a, b, out, options)
    device, stream = call_place(a, b, bias, out)
    operands = _operands(a, b, bias, out, device)
    dtypes = (a.dtype, b.dtype, operands.out.dtype)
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
    problem = dispatch.resolved(problem)
    try:
        run, body = multiplied.plan_with_label(operands, problem, stream)
    except Declined as refused:
        raise no_body(refused, device.target) from refused
    external = body != multiplied.own
    algorithm = body if external else dispatch.planned(MatmulCandidate, problem).name
    inputs = (structure(a), structure(b))
    if bias is not None:
        inputs += (structure(bias),)
    decision = dispatch.decision(
        MatmulCandidate, problem, inputs, algorithm, (body,), route="external" if external else "plan"
    )
    return MatmulPlan(out=operands.out, algorithm=algorithm, run=run, decision=decision)


def _sparse_plan(a: Rows | Coo | NM, b: Matrix, out: Matrix | None, options: ProductOptions | None) -> MatmulPlan:
    """Run once to validate and bind the same buffers and stream for subsequent calls."""
    device, stream = call_place(a.values, b, out)
    if stream.capturing:
        raise RuntimeError("prepare a sparse product before graph capture")
    dispatch = dispatcher(device.target)
    problem = dispatch.resolved(sparse_problem(a, b, out, options, device.target, Op.SPMM))
    candidate = cast(SpmmCandidate, dispatch.planned(SpmmCandidate, problem))
    dispatch.admit(candidate, problem)
    result = out if out is not None else device._empty(cast(type[fp], problem.dtypes[-1]), int(a.rows), b.shape[1])
    operands = SpmmOperands(a, b, result)
    try:
        run = candidate.prepare(problem, operands, stream)
        run()
    except Declined as refused:
        raise NoCandidate(f"{candidate.name} declined sparse preparation: {refused}") from refused
    decision = dispatch.decision(SpmmCandidate, problem, (structure(a), structure(b)), candidate.name, route="plan")
    return MatmulPlan(out=result, algorithm=candidate.name, run=run, decision=decision)
