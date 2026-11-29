import inspect
from collections.abc import Hashable, Mapping
from functools import Placeholder, cache, partial, partialmethod
from pathlib import Path
from types import FunctionType, MethodType

import numpy as np

from ...compiler.capture import BoundArgument, BoundScalar, BoundTensor, Callee
from ...compiler.dtypes import PY_BOOL, PY_FLOAT, PY_INT, from_sketch
from ...compiler.ir import Kernel as IrKernel
from ...frontend.kernel import Kernel, Keyword
from ...frontend.memory import Tensor
from ...runtime.api import HostArgument
from ...types.numbers.scalar import Scalar

ACCEPTED = (
    "a kernel, or a functools.partial over a kernel that binds Python numbers, NumPy arrays or device tensors, with a "
    "functools.Placeholder only in a positional slot"
)

type KernelArgument = HostArgument | Kernel | partial


def is_callable(argument: HostArgument) -> bool:
    """Whether a host argument is a kernel or a partial of one, which binds a function rather than a runtime value."""
    return isinstance(argument, Kernel | partial)


def admit(name: str, argument: KernelArgument) -> None:
    """Refuse a callable form krn does not admit, naming the accepted forms, and check the values a kernel's partial
    binds. Runs before anything is captured, so a refused argument compiles nothing."""
    match argument:
        case partialmethod():
            raise TypeError(f"{name}: a functools.partialmethod is not an argument krn admits; pass {ACCEPTED}")
        case partial(func=Kernel()) | Kernel():
            callee(name, argument)
        case partial():
            raise TypeError(
                f"{name}: a functools.partial over a function that is not a kernel is not admitted; pass {ACCEPTED}"
            )
        case MethodType(__func__=Kernel()):
            raise TypeError(
                f"{name}: a bound method of a struct kernel is not an argument krn admits yet; pass {ACCEPTED}"
            )


def callee(param: str, argument: KernelArgument) -> Callee:
    """The function a kernel argument names, with the values its partial binds, each keyed by parameter and slot."""
    match argument:
        case Kernel():
            kernel, bound, keywords = argument, (), {}
        case partial(func=Kernel() as kernel, args=bound, keywords=keywords):
            pass
        case _:
            raise TypeError(f"{param}: a kernel argument is not a kernel or a partial of one; pass {ACCEPTED}")
    name = getattr(kernel.fn, "__qualname__", kernel.name)
    if "<locals>" in name:
        raise TypeError(
            f"{param}: {kernel.name} is defined inside a function, and krn reads a kernel argument from its module: "
            f"define {kernel.name} at module level, or as a method of a struct"
        )
    return Callee(
        param=param,
        path=_source(kernel.fn),
        name=name,
        args=tuple(None if item is Placeholder else _bound(f"{param}.{i}", item) for i, item in enumerate(bound)),
        keywords=tuple((key, _bound(f"{param}.{key}", item)) for key, item in keywords.items()),
    )


@cache
def _source(fn: FunctionType) -> Path:
    """The file a kernel's function is read from, found once a function: every call that passes the kernel asks."""
    return Path(inspect.getsourcefile(fn) or inspect.getfile(fn))


def _bound(name: str, value: HostArgument) -> BoundArgument:
    """A value a partial binds: a Python number of its kind, or a tensor, which becomes the operand `name`."""
    match value:
        case bool():
            return BoundScalar(value=bool(value), dtype=PY_BOOL)
        case int():
            return BoundScalar(value=int(value), dtype=PY_INT)
        case float():
            return BoundScalar(value=float(value), dtype=PY_FLOAT)
        case Scalar():
            return BoundScalar(value=value.value, dtype=from_sketch(value.dtype))
        case np.ndarray() | Tensor():
            return BoundTensor(name=name)
    raise TypeError(
        f"a partial binds a {type(value).__name__} to `{name}`, which krn does not admit: bind Python numbers, NumPy "
        "arrays or device tensors"
    )


def tensors(argument: Keyword) -> tuple[np.ndarray | Tensor, ...]:
    """The tensors a kernel argument's partial binds, in the order of the operands its callee names."""
    if not isinstance(argument, partial):
        return ()
    bound = (*argument.args, *argument.keywords.values())
    return tuple(item for item in bound if isinstance(item, np.ndarray | Tensor))


def key(param: str, argument: HostArgument) -> Hashable:
    """What a kernel argument compiles as: its function, its bound numbers, and the dtype and rank of each tensor it
    binds. Two kernels with the same source and the same bindings share one specialization."""
    return callee(param, argument), tuple((tensor.dtype, len(tensor.shape)) for tensor in tensors(argument))


def operand_arguments(arguments: Mapping[str, HostArgument]) -> dict[str, HostArgument]:
    """Each tensor that the kernel arguments' partials bind, by the operand name its callee gives it."""
    return {
        name: tensor
        for param, argument in arguments.items()
        if is_callable(argument)
        for name, tensor in zip(callee(param, argument).operands(), tensors(argument), strict=True)
    }


def operand_places(arguments: Mapping[str, HostArgument]) -> dict[str, tuple[int, int]]:
    """Where a call holds each tensor of `operand_arguments`: the position of its kernel argument and its place among
    the tensors that argument binds."""
    return {
        name: (position, place)
        for position, (param, argument) in enumerate(arguments.items())
        if is_callable(argument)
        for place, name in enumerate(callee(param, argument).operands())
    }


def operands(ir: IrKernel, arguments: Mapping[str, HostArgument]) -> dict[str, HostArgument]:
    """The values the compiled function takes, in its parameter order: the declared arguments, then the tensors the
    kernel arguments bind. A kernel argument takes no slot of its own."""
    pool = {name: value for name, value in arguments.items() if not is_callable(value)} | operand_arguments(arguments)
    return {name: pool[name] for name, _ in ir.params}
