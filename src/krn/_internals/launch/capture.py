import inspect
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import is_dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from types import FunctionType
from typing import get_args, get_origin

import numpy as np

from ...compiler.capture import NeedsConstant, definition_of, roles
from ...compiler.composition import Composition, composed
from ...compiler.dtypes import Arithmetic, Dtype, Sketch, as_dtype
from ...compiler.ir import Facts, TensorType
from ...compiler.ir import Kernel as IrKernel
from ...compiler.program.constants import WRITTEN
from ...compiler.program.parts import Program
from ...compiler.program.splitter import split
from ...compiler.source import Module, Role, location_of
from ...constants import KERNELS
from ...errors import CaptureError, UnknownName
from ...facts.targets import Target
from ...frontend.kernel import Kernel
from ...frontend.memory import Tensor
from ...layout import layout_of
from ...runtime.api import HostArgument
from ...runtime.arguments import (
    consts_of,
    dtypes_of,
    module_classes,
    numbers_of,
    ranks_of,
    scalars_of,
    struct_fields,
    structs_of,
)
from ...runtime.settings import current_settings
from .. import operation
from ..annotations import Annotation, evaluated, signature
from ..dataclass import value
from ..forms import passed_operation
from .callables import callee, is_callable, operand_arguments, operands


@lru_cache(maxsize=KERNELS)
def constant_parameters[**P, R](function: Kernel[P, R]) -> Mapping[str, type]:
    """Compile-time parameters of a kernel by name: each `type[X]` parameter, which takes a number type."""
    return {name: type for name, a in _annotations(function).items() if get_origin(a) is type}


def _type_parameters[**P, R](function: Kernel[P, R]) -> Mapping[str, str]:
    """The type parameter each `type[X]` parameter of a kernel binds, by name: `acc: type[A]` binds `A`."""
    return {
        name: get_args(a)[0].__name__
        for name, a in _annotations(function).items()
        if get_origin(a) is type and hasattr(get_args(a)[0], "__constraints__")
    }


def _annotations[**P, R](function: Kernel[P, R]) -> dict[str, Annotation]:
    module = sys.modules[function.fn.__module__]
    return {name: evaluated(p.annotation, module) for name, p in signature(function.fn).parameters.items()}


def _bound_dtypes[**P, R](function: Kernel[P, R], composition: Composition) -> dict[str, Dtype]:
    """The dtype each type parameter of `function` takes in this capture.

    The keyword the call names, or the dtype of an argument the kernel annotates with it (`x: E`, `x: Tile[E]`)."""
    bound: dict[str, Dtype] = {}
    for name, annotation in _annotations(function).items():
        typed = operation.kernel_parameter_type(operation.function_of(function.fn), annotation)
        if typed is not None and name in composition.dtypes:
            bound.setdefault(typed, composition.dtypes[name])
    return {**bound, **composition.type_arguments}


@value
class Captured:
    """A capture and the entry ints it folded: `keyed` holds each plain int entry argument whose value a constant place
    of the kernel needed (a range step, a tile extent), by name with the value it took."""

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
    capture folds it, so a launch, `explain` and `krn.debug.capture` all take their IR from here and what an explanation
    or an emission shows is what runs."""
    supplied = dict(keyed or {})
    named = dict(zip(signature(function.fn).parameters, arguments, strict=True))
    while True:
        try:
            captured = _captured(function, arguments, target, type_arguments or {}, supplied)
        except NeedsConstant as needs:
            fresh = {
                name: found
                for name in needs.entries
                if name not in supplied and (found := entry_value(named, name)) is not None
            }
            if not fresh:
                raise
            supplied |= fresh
        else:
            return Captured(kernel=captured, keyed=tuple(sorted(supplied.items())))


def entry_value(arguments: Mapping[str, HostArgument], path: str) -> int | None:
    """The plain int that the entry `path` names, or None when it is not one.

    A path is an argument, a field of a struct argument as `cfg.step`, or an extent of an array as `x.shape.1`. A bool,
    a float and a typed number are not rescued."""
    head, *fields = path.split(".")
    found = arguments.get(head)
    for field in fields:
        found = _step(found, field)
    return found if isinstance(found, int) and not isinstance(found, bool) else None


def _step(found: HostArgument | tuple[int, ...] | None, field: str) -> HostArgument | tuple[int, ...] | None:
    """One step of an entry path.

    A digit indexes a tuple (a shape) or the positionals a `partial` binds, a name reads a field of a struct or a
    keyword a `partial` binds; anything else has nothing under that name."""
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
    function, composition = _routed(function, arguments, target, type_arguments, keyed)
    try:
        captured = composed(composition)
    except UnknownName as unknown:
        raise _explained(unknown, function) from None
    names = signature(function.fn).parameters
    inputs = dict(zip(names, arguments, strict=True))
    return replace(
        captured,
        dense=frozenset(name for name, each in inputs.items() if _is_dense(each)),
        facts=_facts(captured, operands(captured, inputs), keyed),
    )


def _routed[R](
    function: Kernel[..., R],
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch],
    keyed: Mapping[str, int],
) -> tuple[Kernel[..., R], Composition]:
    """The kernel whose body runs these arguments, `function` or one registered for it, and its capture."""
    composition = _composition(function, arguments, target, type_arguments, keyed)
    body = operation.kernel_route(
        operation.function_of(function.fn),
        target,
        _bound_dtypes(function, composition),
        current_settings().numerics.reproducibility,
        composition.ranks,
    )
    if body is None:
        return function, composition
    function = function.routed(body)
    return function, _composition(function, arguments, target, type_arguments, keyed)


def steps_of[R](
    function: Kernel[..., R],
    arguments: tuple[HostArgument, ...],
    target: Target,
    type_arguments: Mapping[str, Dtype | Sketch],
) -> tuple[Program, Module, FunctionType] | None:
    """The steps of a kernel on these arguments, its module and its function, None for a kernel of one."""
    if not isinstance(function.fn, FunctionType) or function.fn.__qualname__ in WRITTEN:
        return None
    function, composition = _routed(function, arguments, target, type_arguments, {})
    module, own = Module.read(composition.path), operation.function_of(function.fn)
    kinds = {name: TensorType(composition.dtypes[name], rank) for name, rank in composition.ranks.items()}
    program = split(definition_of(module, composition.name, composition.site), module, kinds)
    return None if program is None else (program, module, own)


def _facts(ir: IrKernel, values: Mapping[str, HostArgument], keyed: Mapping[str, int]) -> tuple[Facts, ...]:
    """The facts of each tensor of a call, which the IL may rely on because the specialization is keyed by them.

    They are its layout class, whether it is empty, and the extents among the entry ints `keyed` (`x.shape.1`)."""
    return tuple(
        Facts(
            name,
            layout.unit_axis,
            layout.narrow,
            0 not in argument.shape,
            tuple((axis, n) for axis in range(kind.rank) if (n := keyed.get(f"{name}.shape.{axis}")) is not None),
        )
        for name, kind in ir.params
        if isinstance(kind, TensorType) and isinstance(argument := values[name], np.ndarray | Tensor)
        for layout in (layout_of(argument),)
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
            numbers=composition.numbers,
            structs=composition.structs,
            values=composition.values,
            target=target,
            classes=composition.classes,
            callees=composition.callees,
            operations=composition.operations,
            type_arguments=composition.type_arguments,
            methods=composition.methods,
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
    are operands of the entry, named by their callee, so they have element types and ranks like the parameters do."""
    names = tuple(signature(function.fn).parameters)
    constant = constant_parameters(function)
    typed = _type_parameters(function)
    passed = {typed[name]: arg for name, arg in zip(names, arguments, strict=True) if name in typed}
    operands = operand_arguments(dict(zip(names, arguments, strict=True)))
    structs = tuple(structs_of(names, arguments))
    path = Path(inspect.getsourcefile(function.fn) or inspect.getfile(function.fn))
    Module.read(path).bind(function.fn.__globals__ if isinstance(function.fn, FunctionType) else {})
    return Composition(
        path=path,
        name=getattr(function.fn, "__qualname__", function.name),
        target=target,
        arithmetic=Arithmetic.STRICT,
        settings=current_settings(),
        consts={path: consts_of(struct) for path, struct in structs},
        dtypes={
            **dtypes_of(names, arguments, target.arch),
            **scalars_of(names, arguments),
            **dtypes_of(tuple(operands), tuple(operands.values()), target.arch),
        },
        ranks={**ranks_of(names, arguments), **ranks_of(tuple(operands), tuple(operands.values()))},
        numbers=numbers_of(names, arguments, target.arch),
        structs={path: type(struct).__name__ for path, struct in structs},
        values={
            **{
                name: bool(arg) if isinstance(arg, np.bool_) else arg
                for name, arg in zip(names, arguments, strict=True)
                if (name in constant and isinstance(arg, int | float)) or isinstance(arg, bool | np.bool_)
            },
            **keyed,
        },
        classes=module_classes(function.fn),
        callees={name: callee(name, arg) for name, arg in zip(names, arguments, strict=True) if is_callable(arg)},
        operations=_operations(names, arguments),
        breakpoints=os.environ.get("PYTHONBREAKPOINT"),
        site=location_of(operation.function_of(function.fn)),
        type_arguments={name: as_dtype(element) for name, element in {**type_arguments, **passed}.items()},
        filled=frozenset(path for name, arg in zip(names, arguments, strict=True) for path in _filled(name, arg)),
        absent=frozenset(name for name, arg in zip(names, arguments, strict=True) if arg is None),
        methods={name: arg for name, arg in zip(names, arguments, strict=True) if isinstance(arg, str)},
    )


def _operations(names: Sequence[str], arguments: Sequence[HostArgument]) -> dict[str, FunctionType]:
    """The operations a launch passes, by parameter."""
    found = {name: passed_operation(argument) for name, argument in zip(names, arguments, strict=True)}
    return {name: function for name, function in found.items() if function is not None}


def _filled(path: str, argument: HostArgument) -> Iterator[str]:
    """The entries under `path` that the launch signature keys at 1 or more.

    They are a plain int above 0, an array with no empty axis, and those among a struct's fields."""
    match argument:
        case bool() | np.bool_():
            return
        case int() if argument > 0:
            yield path
        case np.ndarray() | Tensor() if 0 not in argument.shape:
            yield path
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            fields = (name for name, folded in struct_fields(type(argument)) if not folded)
            for name in fields:
                yield from _filled(f"{path}.{name}", getattr(argument, name))
