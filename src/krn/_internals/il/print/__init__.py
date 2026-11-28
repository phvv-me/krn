"""The printer of the legal IL: a legal kernel in, the LLVM module of its target's dialect out (AIR, NVVM or HOST), the
same `Module` the backends take from today's printer, so the build steps after it do not change."""

from ....facts.targets import Target
from ...nvvm.module import Module
from ...nvvm.names import llvm_name
from ..context import Refusal
from ..ops import Raise, Return
from ..regions import Kernel
from ..types import Stage
from ..values import Value
from .abi import Abi
from .failure import LaneFailure, element_trips
from .llvm import Types
from .module import IlModule
from .printer import DIRECT, Printer


def print_module(kernel: Kernel, target: Target, lanes: int, *, lineinfo: bool = False, debug: bool = False) -> Module:
    """The module of the legal `kernel` on `target`, launched with `lanes` threads a block. A node the printer cannot
    spell yet is a `Refusal`, which sends the build to today's printer."""
    origin = kernel.origin
    if kernel.stage is not Stage.LEGAL:
        raise Refusal("kernel", f"the printer takes the legal stage, and {kernel.name} is {kernel.stage}")
    if origin is None:
        raise Refusal("kernel", f"{kernel.name} carries no captured kernel to read the launch ABI from")
    module = IlModule(target.arch)
    module.block(lanes)
    if lineinfo or debug:
        module.line_tables(origin.span.file, debug=debug)
    # a workspace pointer is the slot of the one-dimensional tensor the origin declares under its name
    names = {value: _name(kernel, value) for value in (*kernel.params, *(w.ptr for w in kernel.workspaces))}
    signature = Abi.signature(origin, module.dialect)
    slots = {parameter.name for parameter in signature.flat}
    if unknown := [name for name in names.values() if name not in slots]:
        raise Refusal("kernel", f"{kernel.name} has parameters {unknown} that are no slot of the launch ABI")
    function = module.function(kernel.name, signature.bound, origin.span, signature.block)
    errors = origin.errors
    failure = None if errors is None else LaneFailure(function, origin, errors, element_trips(kernel))
    if failure is not None:
        module.report(failure.record)
    printer = Printer(module, function, kernel, lanes, Types(module.dialect), function, failure=failure)
    for value, name in names.items():  # a constant keyed by value has its launch slot, unread
        printer.bind(value, f"%{llvm_name(name)}")
    match printer.region(kernel.body):
        case None | Return():
            pass
        case Raise() as terminator:
            printer.fail(terminator)
        case terminator:
            raise Refusal(
                "kernel", f"the kernel body ends in {type(terminator).__name__}, not a return", terminator.span
            )
    if failure is not None:
        failure.finish()
    for decision in kernel.decisions:
        module.decide(decision.what, decision.value or decision.pass_name, decision.why)
    return module


def _name(kernel: Kernel, value: Value) -> str:
    """The ABI name of a parameter or workspace, which the IL keeps as the value's name."""
    if value.name is None:
        raise Refusal("kernel", f"a parameter of {kernel.name} has no name, which the launch ABI binds it by")
    return value.name


__all__ = ["DIRECT", "print_module"]
