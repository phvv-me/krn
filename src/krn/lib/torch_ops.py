"""Bind a krn operator to `torch.library.custom_op`, the one place its schema and admission rules are written.

An operator takes `torch.Tensor`, `int`, `float` or `bool` and returns a fresh `torch.Tensor`, so its schema carries no
write annotation and torch refuses, at each call, an output that shares storage with an input. An in-place adapter names
every tensor it writes in `mutates`: the schema then carries the matching `(a!)` annotation, and the operator returns
`None`. A write to a tensor argument that `mutates` does not name is refused before it runs, since a dispatch mode
reads the schema of every operator the body calls. A device outside `cpu`, `cuda` and `mps`, tensors on two devices,
or a non-contiguous tensor, is refused before the body runs, never copied.

The fake implementation is the same admitted body run on fake tensors, so `torch.compile` and `torch.export` infer the
output without a launch, and the write refusal applies there too. A body that branches on tensor values therefore cannot
be compiled: a failure a compiled forward must report goes through an in-place flag that the caller reads before the
output is consumed. The function `register_autograd` attaches a backward to a fresh-output operator; the inputs it names
are the only ones saved for it.

The adapter adds no synchronization: the body returns once its torch operations are queued, so on a device the
output may still be in flight. A failure the body raises reaches the caller at the call, before any consumer runs,
because its own check reads a value and so waits for the device. A failure a flag records reaches the caller only
through `boundary`, which waits for the device, reads the flag and raises. The adapter never calls it, so a consumer
that skips it reads the output unchecked.
"""

import functools
from annotationlib import Format, get_annotations
from collections.abc import Callable, Iterable

import torch
from torch._ops import OpOverload
from torch.autograd.function import BackwardCFunction
from torch.utils._python_dispatch import TorchDispatchMode

from .._internals.annotations import signature

type SchemaValue = torch.Tensor | int | float | bool

SCHEMA_TYPES = (torch.Tensor, int, float, bool)
DEVICES = ("cpu", "cuda", "mps")


def register(
    name: str, fn: Callable[..., torch.Tensor | None], *, mutates: tuple[str, ...] = ()
) -> torch.library.CustomOpDef:
    """Register `fn` as the operator `krn::<name>`; `mutates` lists the tensor parameters it writes in place."""
    hints = get_annotations(fn, format=Format.VALUE)  # a schema takes the real types, so every name must resolve
    parameters = signature(fn).parameters
    for parameter in parameters.values():
        hint = hints.get(parameter.name)
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD) or hint not in SCHEMA_TYPES:
            raise TypeError(
                f"krn::{name} parameter {parameter.name!r} has type {hint!r}: a torch schema takes torch.Tensor, "
                "int, float or bool, so pass a tensor or a scalar and no *args or **kwargs"
            )
    tensors = {parameter for parameter in parameters if hints[parameter] is torch.Tensor}
    returns = hints.get("return")
    if mutates:
        if unknown := set(mutates) - tensors:
            raise ValueError(f"krn::{name} mutates {sorted(unknown)}, which are not tensor parameters")
        if returns is not None:
            raise TypeError(f"krn::{name} writes {list(mutates)} in place, so it returns None, not {returns!r}")
    elif returns is not torch.Tensor:
        raise TypeError(
            f"krn::{name} returns a fresh output, so it returns torch.Tensor, not {returns!r}: "
            "list the tensors it writes in `mutates` to make it an in-place adapter"
        )
    admitted = _admitted(name, fn, mutates)
    op = torch.library.custom_op(f"krn::{name}", mutates_args=mutates)(admitted)
    op.register_fake(admitted)
    return op


def register_autograd(name: str, backward: Callable[..., tuple[torch.Tensor | None, ...]]) -> None:
    """Differentiate `krn::<name>` with `backward(grad, *reads) -> grads`, one gradient per input.

    The backward names the inputs it reads after the output gradient, by parameter name. torch saves only tensors for
    backward, so each name must be a tensor input, and `save_for_backward` keeps each one. Its body is torch operations
    or other krn operators.
    """
    schema = getattr(torch.ops.krn, name).default._schema
    if not schema.returns:
        raise TypeError(f"krn::{name} writes in place and returns None, so it has no output to differentiate")
    types = {argument.name: str(argument.type) for argument in schema.arguments}
    _, *reads = signature(backward).parameters
    if unknown := set(reads) - set(types):
        raise TypeError(
            f"krn::{name} backward reads {sorted(unknown)}, which are not inputs of krn::{name}: {list(types)}"
        )
    if scalars := [read for read in reads if types[read] != "Tensor"]:
        raise TypeError(
            f"krn::{name} backward reads {scalars}, which are not tensors: torch saves only tensors for backward, "
            "so pass each one as a 0-dimensional tensor"
        )
    saved = [input for input in types if input in reads]

    def setup_context(ctx: BackwardCFunction, inputs: tuple[SchemaValue, ...], output: torch.Tensor) -> None:
        pairs = zip(types, inputs, strict=True)
        ctx.save_for_backward(*(value for input, value in pairs if input in saved and isinstance(value, torch.Tensor)))

    def autograd(ctx: BackwardCFunction, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        return backward(grad, **dict(zip(saved, ctx.saved_tensors, strict=True)))

    torch.library.register_autograd(f"krn::{name}", autograd, setup_context=setup_context)


def boundary(flag: torch.Tensor, error: Exception) -> None:
    """Wait for the device, then raise `error` when a flagged operator recorded its failure in `flag`.

    Call it before any consumer of the flagged output and after each graph replay. The adapter does not call it, so a
    consumer that reads the output without it gets no check.
    """
    if flag.device.type != "cpu":
        torch.accelerator.synchronize(flag.device)
    if flag.item():
        raise error


def _admitted(
    name: str, fn: Callable[..., torch.Tensor | None], mutates: tuple[str, ...]
) -> Callable[..., torch.Tensor | None]:
    parameters = signature(fn)

    @functools.wraps(fn)
    def admitted(*args: SchemaValue, **kwargs: SchemaValue) -> torch.Tensor | None:
        tensors = {
            key: value
            for key, value in parameters.bind(*args, **kwargs).arguments.items()
            if isinstance(value, torch.Tensor)
        }
        for tensor in tensors.values():
            _admit(name, tensor)
        _admit_one_device(name, tensors.values())
        with _WriteGuard(name, tensors, mutates):
            return fn(*args, **kwargs)

    return admitted


class _WriteGuard(TorchDispatchMode):
    """Refuse a write to an input that `mutates` does not name, before the operator performs it.

    The schema of each operator decides a write, not the version counter, which torch does not advance inside a fake
    call. An argument the schema marks as written counts when it shares storage with an input.
    """

    def __init__(self, name: str, inputs: dict[str, torch.Tensor], mutates: tuple[str, ...]) -> None:
        super().__init__()
        self._name = name
        self._inputs = inputs
        self._mutates = mutates

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Iterable[type],
        args: tuple[torch.Tensor | int | float | bool | None, ...] = (),
        kwargs: dict[str, torch.Tensor | int | float | bool | None] | None = None,
    ) -> torch.Tensor | None:
        kwargs = kwargs or {}
        bound = dict(zip((argument.name for argument in func._schema.arguments), args, strict=False)) | kwargs
        for argument in func._schema.arguments:
            value = bound.get(argument.name)
            if argument.alias_info is None or not argument.alias_info.is_write or not isinstance(value, torch.Tensor):
                continue
            for key, tensor in self._inputs.items():
                if key not in self._mutates and _root(value) is _root(tensor):
                    raise RuntimeError(
                        f"krn::{self._name} writes in place to {key!r}, which `mutates` does not name: list that "
                        "parameter in `mutates`, since torch cannot see the write; the write was refused"
                    )
        return func(*args, **kwargs)


def _root(tensor: torch.Tensor) -> torch.Tensor:
    while tensor._base is not None:
        tensor = tensor._base
    return tensor


def _admit(name: str, tensor: torch.Tensor) -> None:
    if tensor.device.type not in DEVICES:
        raise NotImplementedError(
            f"krn::{name} runs on {', '.join(DEVICES)}, not on {tensor.device.type}: move the tensor to one of them, "
            "krn does not copy it for you"
        )
    if not tensor.is_contiguous():
        raise ValueError(
            f"krn::{name} needs a contiguous tensor, got strides {tensor.stride()}: call .contiguous() yourself, "
            "krn does not copy it for you"
        )


def _admit_one_device(name: str, tensors: Iterable[torch.Tensor]) -> None:
    devices = sorted({str(tensor.device) for tensor in tensors})
    if len(devices) > 1:
        raise NotImplementedError(
            f"krn::{name} takes tensors on one device, got {' and '.join(devices)}: move them to the same device, "
            "krn does not copy them for you"
        )
