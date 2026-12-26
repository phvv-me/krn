"""The dense product of two matrices: krn's own kernel, and the library of each vendor."""

from collections.abc import Callable, Hashable, Mapping
from functools import partial

from ...compiler.dtypes import from_sketch
from ...facts.targets import NV, Apple, Target
from ...frontend.tensor import Tensor
from ...lang.apple import mps, mpsgraph
from ...lang.nv import cublaslt
from ...runtime.api import Device, Stream
from ...runtime.settings import current_settings
from ...types.numbers.floating import bf16, name_of
from ..candidates import Compute, Declined, LibraryTargetError, NoCandidate, Operands, Problem
from ..general import General
from ..routes import Work, seconds
from . import dense

type Run = Callable[[], Tensor | None]


def product_work(operands: Operands, problem: Problem) -> Work:
    """The size of a product as its bodies' routes read it.

    krn's own kernel launches one block a tile of the output, so an output of fewer tiles than the device has compute
    units (a product deep in `k` and small in its result) leaves the rest idle."""
    device, size = operands.out.device, from_sketch(problem.dtypes[0]).storage_bytes
    return Work.product(problem.shape, size, dense.blocks(device.target, problem), device.adapter.limits.compute_units)


def _costs(function: str, operands: Operands, problem: Problem, stream: Stream | None) -> Mapping[str, float]:
    """The seconds of each measured body of the product: `matmul` as a call, `matmul_plan` as a plan of one."""
    work = product_work(operands, problem)
    return seconds(operands.out.device.adapter, function, name_of(problem.dtypes[0]), work)


def _key(operands: Operands, problem: Problem, stream: Stream | None) -> Hashable:
    return problem


def _pinned() -> str | None:
    """The body `dispatch.matmul` (or `dispatch.mode`) pins the product to, or None to let the rules name it."""
    dispatch = current_settings().dispatch
    mode = dispatch.matmul or dispatch.mode
    return None if mode == "auto" else mode


def _placed(operands: Operands, problem: Problem, stream: Stream | None) -> Device:
    return operands.out.device


@partial(
    General,
    costs=partial(_costs, "matmul"),
    plan_costs=partial(_costs, "matmul_plan"),
    key=_key,
    pin=_pinned,
    prepare=dense.prepare,
    device=_placed,
)
def multiplied(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """The product of `operands`, queued on `stream`, by the body whose measured route takes the least time.

    A plan makes once what a body builds on every call: a kernel's tiling and launch, a library's plan and workspace."""
    dense.prepare(operands, problem, stream)()


def _library(
    condition: type[NV | Apple], label: str, prepare: Callable[[Operands, Problem, Stream | None], Run]
) -> None:
    """Add a vendor's library, whose product is the plan that `prepare` makes, run once."""

    def body(operands: Operands, problem: Problem, stream: Stream | None) -> None:
        prepare(operands, problem, stream)()

    multiplied.on(condition, label=label, prepare=prepare, library=True)(body)


def _prepared_mps(operands: Operands, problem: Problem, stream: Stream | None) -> Run:
    """MPS's matrix multiplication, for float16 and float32."""
    _exact(problem, "MPS")
    return mps.prepare(operands.a, operands.b, operands.out, stream=stream)


def _prepared_graph(operands: Operands, problem: Problem, stream: Stream | None) -> Run:
    """MPSGraph's, for bfloat16."""
    _exact(problem, "MPSGraph")
    if problem.dtypes != (bf16, bf16, bf16):
        raise Declined("MPSGraph takes the product of bfloat16 matrices; MPS takes float16 and float32 ones")
    return mpsgraph.prepare(operands.a, operands.b, operands.out, stream=stream)


def _exact(problem: Problem, who: str) -> None:
    if problem.precision is not Compute.EXACT:
        raise Declined(f"{who} has no {problem.precision} precision")


_library(NV, "cublaslt", cublaslt.prepare)
_library(Apple, "mps", _prepared_mps)
_library(Apple, "mpsgraph", _prepared_graph)


def no_body(refused: Declined, target: Target) -> NoCandidate:
    """The refusal of a product that no body took, which names the pin that limited the call where there is one."""
    if (pin := _pinned()) is not None:
        return LibraryTargetError(f"dispatch.matmul={pin}", target.arch, str(refused), "use dispatch.mode=auto")
    return NoCandidate(str(refused))
