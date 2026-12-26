"""Reflect specialized kernel callbacks without reading tensor data."""

from collections.abc import Callable
from functools import Placeholder, partial
from types import FunctionType
from typing import cast

import numpy as np

from .. import Kernel, Tensor
from ..compiler.callback import Callback, implicit
from ..structure import structure
from ..types import Scalar

type Modifier[R] = Kernel[..., R] | partial[R]
type Function[R] = Modifier[R] | Callable[..., R]


def _snapshot(value):
    if isinstance(value, partial | FunctionType):
        return bind(value)
    if isinstance(value, Scalar):
        return value.dtype(value.value)
    return value


def bind[R](function: Function[R]) -> Modifier[R]:
    """Detach mutable keyword bindings before a replay can remember them."""
    if isinstance(function, Kernel):
        return function
    if isinstance(function, FunctionType):
        code = function.__code__
        cells = function.__closure__
        if not function.__defaults__ and not function.__kwdefaults__:
            body = cast("Kernel[..., R]", implicit(code))
            if not cells:
                return body
            return partial(body, *(_snapshot(cell.cell_contents) for cell in cells))
        positional = function.__defaults__ or ()
        keywords = function.__kwdefaults__ or {}
        values = (*positional, *keywords.values())
        absent = tuple(i for i, item in enumerate(values) if item is None)
        body = cast("Kernel[..., R]", implicit(code, len(positional), tuple(keywords), absent))
        return partial(
            body,
            *(_snapshot(cell.cell_contents) for cell in cells or ()),
            *(_snapshot(item) for item in values if item is not None),
        )
    if not isinstance(function, partial):
        raise TypeError("expected a Python function, kernel or partial as a callback")
    body = bind(function.func)
    args = tuple(map(_snapshot, function.args))
    kwargs = {key: _snapshot(value) for key, value in function.keywords.items()}
    return partial(body, *args, **kwargs)


def name(function: Modifier) -> str:
    kernel = function if isinstance(function, Kernel) else function.func
    if not isinstance(kernel, Kernel):
        raise TypeError("expected a kernel callback")
    return kernel.name


def _label(value) -> str:
    if value is Placeholder:
        return "Placeholder"
    if isinstance(value, Tensor):
        return str(structure(value))
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype}, strides={value.strides})"
    if isinstance(value, Scalar | int | float):
        return repr(value)
    return type(value).__name__


def bindings(prefix: str, function: Modifier) -> tuple[tuple[str, str], ...]:
    """Keep positional slots and keyword names distinct in schedule comparisons."""
    if isinstance(function, Kernel):
        return ()
    fields = []
    source = function.func.fn if isinstance(function.func, Kernel) else None
    for key, value in (*enumerate(function.args), *function.keywords.items()):
        if isinstance(source, Callback) and isinstance(key, int) and key < len(source.captures):
            key = source.captures[key]
        path = f"{prefix}.{key}"
        fields.append((path, name(value) if isinstance(value, Kernel | partial) else _label(value)))
        if isinstance(value, partial):
            fields.extend(bindings(path, value))
    return tuple(fields)
