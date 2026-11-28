"""Capture a `@kernel` function for one target, with the host arguments that fix its constants, dtypes and structs."""

import inspect
import os
import sys
from collections.abc import Mapping
from dataclasses import is_dataclass, replace
from functools import cache, partial
from pathlib import Path
from types import FunctionType
from typing import get_args, get_origin

import numpy as np

from ...compiler.capture import NeedsConstant, roles
from ...compiler.composition import Composition, composed
from ...compiler.dtypes import Arithmetic, Dtype, Sketch, as_dtype
from ...compiler.ir import Kernel as IrKernel
from ...compiler.source import Module, Role, location_of
from ...errors import CaptureError, UnknownName
from ...facts.targets import Target
from ...frontend.kernel import Kernel
from ...frontend.memory import Tensor
from ...frontend.records import Const
from ...layout import layout_of
from ...runtime.api import HostArgument
from ...runtime.arguments import _consts, _dtypes, _ranks, _scalars, _structs, module_classes
from ...runtime.settings import current_settings
from .. import operation
from ..annotations import evaluated, signature
from ..dataclass import value
from ..forms import Form
from .callables import callee, is_callable, operand_arguments


@cache
def constant_parameters[**P, R, S, **Q](function: Kernel[P, R, S, Q]) -> Mapping[str, type]:
    """The compile-time parameters of a kernel by name, each with the Python type it takes: int, float or bool for a
    `Const`, and `type` for a number type a parameter annotated `type[X]` takes."""
    annotations = _annotations(function)
    return {
        name: type if get_origin(a) is type else get_args(a)[0]
        for name, a in annotations.items()
        if get_origin(a) in (Const, type)
    }


def type_parameters[**P, R, S, **Q](function: Kernel[P, R, S, Q]) -> Mapping[str, str]:
    """The type parameter each `type[X]` parameter of a kernel binds, by parameter name: `acc: type[A]` binds `A`."""
    return {
        name: get_args(a)[0].__name__
        for name, a in _annotations(function).items()
        if get_origin(a) is type and hasattr(get_args(a)[0], "__constraints__")  # a type parameter, not a type
    }


def _annotations[**P, R, S, **Q](function: Kernel[P, R, S, Q]) -> dict[str, object]:
    module = sys.modules[function.fn.__module__]
    return {name: evaluated(p.annotation, module) for name, p in signature(function.fn).parameters.items()}


def _bound_dtypes[**P, R, S, **Q](function: Kernel[P, R, S, Q], composition: Composition) -> dict[str, Dtype]:
    """The dtype each type parameter of `function` takes in this capture: the keyword the call names, or the dtype of an
    argument the kernel annotates with the parameter (`x: E`, `x: Tile[E]`)."""
    bound: dict[str, Dtype] = {}
    for name, annotation in _annotations(function).items():
        typed = operation.kernel_parameter_type(operation.function_of(function.fn), annotation)
        if typed is not None and name in composition.dtypes:
            bound.setdefault(typed, composition.dtypes[name])
    return {**bound, **composition.type_arguments}


@value
class Captured:
    """A capture and the entry ints it folded: `keyed` holds each plain int entry argument whose value a constant place
    of the kernel needed (a range step, a tile extent), by name with the value it took. A launch keys its plan by
    exactly these, so an int used only as a bound or in arithmetic never recompiles (W3)."""

    kernel: IrKernel
    keyed: tuple[tuple[str, int], ...] = ()


def capture_kernel[R](
    function: Kernel[..., R],
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch] | None = None,
    keyed: Mapping[str, int] | None = None,
) -> Captured:
    """The checked IR of `function` on `target`, shared by every launcher that captures the same inputs, folded as the
    capture folds it, so a launch, `explain` and `krn.debug.capture` all take their IR from here and what an
    explanation or an emission shows is what runs. The type arguments are the type parameters the call names by
    keyword, such as `A=T.f16`.

    keyed: entry ints whose values an earlier capture of this signature needed, which this capture takes up front. A
    constant place that asks for another plain int entry (`NeedsConstant`) gets its value and the kernel is captured
    again, once for each entry that is new; any other refusal, and an entry that is not a plain int, is raised as it is.
    """
    supplied = dict(keyed or {})
    while True:
        try:
            captured = _captured(function, arguments, target, type_arguments or {}, supplied)
        except NeedsConstant as needs:
            fresh = {
                name: found
                for name in needs.entries
                if name not in supplied and (found := entry_value(function, arguments, name)) is not None
            }
            if not fresh:
                raise
            supplied |= fresh
        else:
            return Captured(kernel=captured, keyed=tuple(sorted(supplied.items())))


def entry_value[R](function: Kernel[..., R], arguments: tuple[HostArgument, ...], path: str) -> int | None:
    """The plain int that the entry `path` names (an argument, a field of a struct argument as `cfg.step`, or an extent
    of an array as `x.shape.1`), or None when it is not one: a bool, a float and a typed number are not rescued."""
    head, *fields = path.split(".")
    found = dict(zip(signature(function.fn).parameters, arguments, strict=True)).get(head)
    for field in fields:
        found = _step(found, field)
    return found if isinstance(found, int) and not isinstance(found, bool) else None


def _step(found: object, field: str) -> object:
    """One step of an entry path. A digit indexes a tuple (a shape) or the positionals a `partial` binds, a name reads a
    field of a struct or a keyword a `partial` binds; anything else has nothing under that name."""
    match found:
        case partial() if field.isdigit():
            return found.args[int(field)] if int(field) < len(found.args) else None
        case partial():
            return found.keywords.get(field)
        case tuple() if field.isdigit():
            return found[int(field)] if int(field) < len(found) else None
    return getattr(found, field, None)


def _captured[R](
    function: Kernel[..., R],
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch],
    keyed: Mapping[str, int],
) -> IrKernel:
    """One capture of `function` with the entry ints `keyed` folded in."""
    composition = _composition(function, arguments, target, type_arguments, keyed)
    body = operation.kernel_route(
        operation.function_of(function.fn),
        target,
        _bound_dtypes(function, composition),
        current_settings().numerics.reproducibility,
        composition.ranks,
    )
    if body is not None:
        function = function.routed(body)
        composition = _composition(function, arguments, target, type_arguments, keyed)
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


def capture_roles(
    function: Kernel,
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch] | None = None,
    keyed: Mapping[str, int] | None = None,
) -> dict[str, frozenset[Role]]:
    """The roles each function played in the capture of `function` with these arguments, without launching it. The
    type arguments and the keyed entry ints are those `capture_kernel` takes, so an explanation binds what a launch
    binds."""
    composition = _composition(function, arguments, target, type_arguments or {}, keyed or {})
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
            operations=composition.operations,
            type_arguments=composition.type_arguments,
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
    keyed: Mapping[str, int],
) -> Composition:
    """What one capture of `function` on `target` reads from its host arguments. The tensors that kernel arguments bind
    are operands of the entry, named by their callee, so they have element types and ranks like the parameters do. The
    entry ints in `keyed` are capture-time values beside the `Const` arguments."""
    names = tuple(signature(function.fn).parameters)
    constant = constant_parameters(function)
    typed = type_parameters(function)
    passed = {typed[name]: arg for name, arg in zip(names, arguments, strict=True) if name in typed}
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
            **{
                name: arg
                for name, arg in zip(names, arguments, strict=True)
                if name in constant and isinstance(arg, int | float)
            },
            **keyed,
        },
        classes=module_classes(function.fn),
        callees={name: callee(name, arg) for name, arg in zip(names, arguments, strict=True) if is_callable(arg)},
        operations={name: arg.function for name, arg in zip(names, arguments, strict=True) if isinstance(arg, Form)},
        breakpoints=os.environ.get("PYTHONBREAKPOINT"),
        site=location_of(operation.function_of(function.fn)),
        type_arguments={name: as_dtype(element) for name, element in {**type_arguments, **passed}.items()},
    )
