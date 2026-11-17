"""Capture a `@kernel` function for one target, with the host arguments that fix its constants, dtypes and structs."""

import inspect
import os
import sys
from collections.abc import Mapping
from dataclasses import is_dataclass, replace
from functools import cache
from pathlib import Path
from types import FunctionType
from typing import get_args, get_origin

import numpy as np

from krn._internals.annotations import evaluated, signature
from krn._internals.launch.callables import callee, is_callable, operand_arguments
from krn.compiler.capture import roles
from krn.compiler.composition import Composition, composed
from krn.compiler.dtypes import Arithmetic, Dtype, Sketch, as_dtype
from krn.compiler.ir import Kernel as IrKernel
from krn.compiler.source import Module, Role
from krn.errors import CaptureError, UnknownName
from krn.facts.targets import Target
from krn.frontend.kernel import Kernel
from krn.frontend.records import Const
from krn.runtime.api import HostArgument
from krn.runtime.arguments import _consts, _dtypes, _ranks, _scalars, _structs, module_classes
from krn.runtime.settings import current_settings

from ...frontend.memory import Tensor
from ...layout import layout_of


@cache
def constant_parameters[**P, R, S, **Q](function: Kernel[P, R, S, Q]) -> Mapping[str, type]:
    """The `Const` parameters of a kernel by name, each with the Python type it takes (int, float or bool)."""
    module = sys.modules[function.fn.__module__]
    parameters = signature(function.fn).parameters
    annotations = {name: evaluated(parameter.annotation, module) for name, parameter in parameters.items()}
    return {name: get_args(a)[0] for name, a in annotations.items() if get_origin(a) is Const}


def capture_kernel[R](
    function: Kernel[..., R],
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch] | None = None,
) -> IrKernel:
    """The checked IR of `function` on `target`, shared by every launcher that captures the same inputs. The type
    arguments are the type parameters the call names by keyword, such as `A=T.f16`."""
    composition = _composition(function, arguments, target, type_arguments or {})
    try:
        captured = composed(composition)
    except UnknownName as unknown:
        raise _explained(unknown, function) from None
    names = signature(function.fn).parameters
    return replace(
        captured, dense=frozenset(name for name, each in zip(names, arguments, strict=True) if _is_dense(each))
    )


def _is_dense(argument: HostArgument) -> bool:
    """Whether an argument is an array stored dense and row-major, so its strides follow from its extents."""
    if not isinstance(argument, np.ndarray | Tensor):
        return False
    layout = layout_of(argument)
    return layout.contiguous and layout.row_major


def capture_roles(function: Kernel, arguments: tuple[HostArgument, ...], target: Target) -> dict[str, frozenset[Role]]:
    """The roles each function played in the capture of `function` with these arguments, without launching it."""
    composition = _composition(function, arguments, target, {})
    try:
        return roles(
            composition.path,
            composition.name,
            consts=composition.consts,
            dtypes=composition.dtypes,
            ranks=composition.ranks,
            structs=composition.structs,
            values=composition.values,
            target=target,
            classes=composition.classes,
            callees=composition.callees,
        )
    except UnknownName as unknown:
        raise _explained(unknown, function) from None


def _explained[R](unknown: UnknownName, function: Kernel[..., R]) -> CaptureError:
    """The refusal for a name the kernel's module does not define. When the globals of `function` hold a krn kernel or a
    `@struct` class under that name, the refusal says it is defined in another cell or file, which krn does not read."""
    value = function.fn.__globals__.get(unknown.name) if isinstance(function.fn, FunctionType) else None
    match value:
        case Kernel():
            noun = "kernel"
        case type() if is_dataclass(value):
            noun = "struct"
        case _:
            return unknown
    return CaptureError(
        unknown.span,
        f"`{unknown.name}` is a krn {noun} defined outside this kernel's module (another notebook cell or file): krn "
        f"reads a kernel's names from its own module's text, so define `{unknown.name}` in the same cell or file",
    )


def _composition[R](
    function: Kernel[..., R],
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch],
) -> Composition:
    """What one capture of `function` on `target` reads from its host arguments. The tensors that kernel arguments bind
    are operands of the entry, named by their callee, so they have element types and ranks like the parameters do."""
    names = tuple(signature(function.fn).parameters)
    constant = constant_parameters(function)
    operands = operand_arguments(dict(zip(names, arguments, strict=True)))
    path = Path(inspect.getsourcefile(function.fn) or inspect.getfile(function.fn))
    # before the key: the cells the kernel names are part of it; a callable with no globals has no namespace to bind
    Module.read(path).bind(function.fn.__globals__ if isinstance(function.fn, FunctionType) else {})
    return Composition(
        path=path,
        name=getattr(function.fn, "__qualname__", function.name),  # `Class.method` for a method of a struct
        target=target,
        arithmetic=Arithmetic.STRICT,
        settings=current_settings(),
        consts={
            name: _consts(arg)
            for name, arg in zip(names, arguments, strict=True)
            if is_dataclass(arg) and not isinstance(arg, type)
        },
        dtypes={
            **_dtypes(names, arguments, target.arch),
            **_scalars(names, arguments),
            **_dtypes(tuple(operands), tuple(operands.values()), target.arch),
        },
        ranks={**_ranks(names, arguments), **_ranks(tuple(operands), tuple(operands.values()))},
        structs=_structs(names, arguments),
        values={
            name: arg
            for name, arg in zip(names, arguments, strict=True)
            if name in constant and isinstance(arg, int | float)
        },
        classes=module_classes(function.fn),
        callees={name: callee(name, arg) for name, arg in zip(names, arguments, strict=True) if is_callable(arg)},
        breakpoints=os.environ.get("PYTHONBREAKPOINT"),
        type_arguments={name: as_dtype(element) for name, element in type_arguments.items()},
    )
