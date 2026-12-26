import logging
from collections.abc import Callable, Hashable, Mapping
from functools import partial

from ...facts.targets import Apple, Target
from ...runtime.api import Device, Stream
from ...runtime.settings import current_settings
from ..candidates import Declined, LibraryTargetError, MatmulCandidate, NoCandidate, Operands, Problem
from ..general import General
from . import apple
from .dispatcher import dispatcher
from .work import product_seconds

NPU = "npu"
log = logging.getLogger(__name__)


def _costs(operands: Operands, problem: Problem, stream: Stream | None) -> Mapping[str, float]:
    """The seconds of each measured body of the product as a call, the Neural Engine's left out.

    `_named_engine` says why it is."""
    return _without_engine(product_seconds(operands.out.device.adapter, problem, planned=False))


def _key(operands: Operands, problem: Problem, stream: Stream | None) -> Hashable:
    """What the rules of a product read of a call: its problem, and whether a bias rides on it."""
    return problem, operands.bias is None


def _pinned() -> str | None:
    """The body `dispatch.matmul` (or `dispatch.mode`) pins the product to, or None to let the rules name it."""
    dispatch = current_settings().dispatch
    mode = dispatch.matmul or dispatch.mode
    return None if mode == "auto" else mode


def _placed(operands: Operands, problem: Problem, stream: Stream | None) -> Device:
    """The device `matmul` placed the product on, where it made or took the result."""
    return operands.out.device


def _named_engine(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The Neural Engine's product, for a call pinned to it alone.

    The engine rounds the product of two entries to a multiple of 2**-16, where every other body keeps float32: one of
    entries under 1/64 was 10% off on an M4 Pro and an M5 Ultra, and MPS's within float16's own rounding (December
    22). The types do not show that, so only `dispatch.matmul=npu`, `krn.lang.apple.npu.matmul` and
    `krn.ops.engines.matmul` reach it."""
    if _pinned() != NPU:
        raise Declined("the Neural Engine rounds the products of small entries away, and takes a product by name alone")
    return apple.prepared_neural_engine(operands, problem, stream)


def _plan_costs(operands: Operands, problem: Problem, stream: Stream | None) -> Mapping[str, float]:
    """The seconds of each measured body of the product as a plan, which pays a body's setup once."""
    return _without_engine(product_seconds(operands.out.device.adapter, problem, planned=True))


def _without_engine(seconds: Mapping[str, float]) -> Mapping[str, float]:
    """`seconds` without the Neural Engine's.

    A body the rule gives no number goes last, so no rule sends the engine a call."""
    return {label: took for label, took in seconds.items() if label != NPU}


def _prepared_portable(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The launch of the dispatcher's choice for the problem as a plan, its checks made at once.

    What that candidate builds on every call is made once (the kernel, its tiling and launch geometry, or the vendor's
    plan and workspace), or the launch is the dispatcher's own for a candidate that holds none or declines to.
    """
    device = operands.out.device
    stream = stream or device.launch_stream()
    dispatch = dispatcher(device.target)
    problem = dispatch.resolved(problem)
    candidate = dispatch.planned(MatmulCandidate, problem)
    if (prepare := getattr(candidate, "prepare", None)) is not None:
        dispatch.admit(candidate, problem)
        try:
            run = prepare(problem, operands, stream)
        except Declined as reason:
            log.info("dispatch: %s cannot prepare %s: %s", candidate.name, problem.op, reason)
        else:
            return run
    return partial(dispatch.launch, MatmulCandidate, problem, operands, stream)


@partial(
    General, costs=_costs, plan_costs=_plan_costs, key=_key, pin=_pinned, prepare=_prepared_portable, device=_placed
)
def multiplied(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """The product of `operands`, queued on `stream`.

    Its portable body runs the library's candidates for the target, krn's own kernel and the vendor's (`dispatcher`),
    in the order of their measured routes; a device with matrix engines of its own has a body for each, tried in the
    same order (`_costs`, and `_plan_costs` for a plan). Nothing is timed by a call."""
    stream = stream or operands.out.device.launch_stream()
    try:
        dispatcher(operands.out.device.target).launch(MatmulCandidate, problem, operands, stream)
    except NoCandidate as refused:
        if isinstance(refused, LibraryTargetError):
            raise
        raise Declined(str(refused)) from refused


@multiplied.on(Apple, label=NPU, prepare=_named_engine)
def neural_engine(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """The Neural Engine beside the GPU, for a float16 product pinned to it."""
    _named_engine(operands, problem, stream)()


multiplied.on(Apple, label="mps", prepare=apple.prepared_mps)(apple.metal_performance_shaders)
multiplied.on(Apple, label="mpsgraph", prepare=apple.prepared_graph)(apple.metal_graph)


def no_body(refused: Declined, target: Target) -> NoCandidate:
    """The refusal of a product that no body took, as `la.matmul` raises it.

    It names the pin that limited the call where there is one, else the reasons of the bodies."""
    if (pin := _pinned()) is not None:
        return LibraryTargetError(f"dispatch.matmul={pin}", target.arch, str(refused), "use dispatch.mode=auto")
    return NoCandidate(str(refused))
