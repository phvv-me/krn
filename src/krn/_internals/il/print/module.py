from collections.abc import Collection

from ....compiler.ir import Kernel as Captured
from ....errors import TargetError
from ....facts.targets import Target
from ..context import Refusal
from ..llvm.argument_block import split
from ..llvm.dialect import dialect_for, named_for
from ..llvm.module import Module
from ..llvm.names import llvm_name
from ..regions import Kernel
from ..types import Stage
from ..values import Value
from .abi import Abi
from .failure import Failure, element_trips
from .llvm import Types
from .printer import Printer


def print_module(kernel: Kernel, target: Target, lanes: int, *, lineinfo: bool = False, debug: bool = False) -> Module:
    """The module of the legal `kernel` on `target`, launched with `lanes` threads a block.

    A node the printer has no spelling for is a `Refusal`, and what the target cannot do is a `TargetError` that names
    it."""
    origin = kernel.origin
    if kernel.stage is not Stage.LEGAL:
        raise Refusal("kernel", f"the printer takes the legal stage, and {kernel.name} is {kernel.stage}")
    if origin is None:
        raise Refusal("kernel", f"{kernel.name} carries no captured kernel to read the launch ABI from")
    module = Module(target)
    module.block(lanes)
    if lineinfo or debug:
        module.line_tables(origin.span.file, debug=debug)
    try:
        _print_kernel(module, kernel, origin)
    except TargetError as error:
        if (named := named_for(dialect_for(target), error)) is not error:
            raise named from error
        raise
    return module


def _print_kernel(module: Module, kernel: Kernel, origin: Captured) -> None:
    """Prints `kernel`, captured as `origin`, into `module`."""
    parameters = Abi(origin, module.dialect).parameters()
    bound, block = split(parameters, module.dialect)
    function = module.function(kernel.name, bound, origin.span, block)
    failure = None
    if origin.errors is not None:
        failure = Failure(function, origin, origin.errors, element_trips(kernel))
        module.report(failure.record)
    printer = Printer(module, function, kernel, Types(module.dialect), failure)
    for value, name in _bound_names(kernel, {parameter.name for parameter in parameters}).items():
        printer.bind(value, f"%{llvm_name(name)}")
    printer.body(kernel.body)
    if failure is not None:
        failure.finish()


def _bound_names(kernel: Kernel, slots: Collection[str]) -> dict[Value, str]:
    """The slot of the launch ABI that each parameter and workspace of `kernel` reads, by the name the IL keeps."""
    names = {value: value.name or "" for value in (*kernel.params, *(space.ptr for space in kernel.workspaces))}
    if unknown := [name for name in names.values() if name not in slots]:
        raise Refusal("kernel", f"{kernel.name} has parameters {unknown} that are no slot of the launch ABI")
    return names
