"""The operation a method of a receiver's class lowers as, derived from the method rather than marked. A property is a
reduction when `krn.frontend.reductions` registers its name. A method is a delegate when its body is a single return of
`math.<name>(self, ...)` and `krn.math` registers `<name>`. Each class is read once from its source, and each name is
derived once. This module imports the operation core, so the frontend types never import it."""

import ast
import inspect
from collections.abc import Iterator
from functools import cache

from krn._internals.operation import registered
from krn._internals.operation_source import named_function


@cache
def _functions(owner: type) -> dict[str, ast.FunctionDef]:
    """The functions of `owner`'s class body by name. A name defined twice, such as an overload and its implementation,
    keeps its last definition, as it does at run time."""
    (cls,) = ast.parse(inspect.getsource(owner)).body
    assert isinstance(cls, ast.ClassDef)
    return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}


def _operation_of(node: ast.AST | None) -> str | None:
    """The operation `x` of a call `math.x(self, ...)`, else None."""
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Name(id="math"), attr=operation), args=[ast.Name(id="self"), *_]):
            return operation
    return None


def _returned_operation(definition: ast.FunctionDef) -> str | None:
    """The operation the single return of a method's body calls, else None."""
    match [node for node in ast.walk(definition) if isinstance(node, ast.Return)]:
        case [ast.Return(value=value)]:
            return _operation_of(value)
    return None


def is_operation(dotted: str) -> bool:
    """Whether a dotted name, such as `krn.math.exp`, names a registered operation. A missing name is not one."""
    try:
        function = named_function(dotted)
    except AttributeError:
        return False
    return registered(function)


@cache
def delegate_target(owner: type, name: str) -> str | None:
    """The dotted name of the operation the method `name` of `owner` lowers as, or None when it is not a delegate: a
    property named as a reduction, or a method whose body is `return math.<name>(self, ...)`."""
    if isinstance(inspect.getattr_static(owner, name, None), property):
        target = f"krn.frontend.reductions.{name}"
    elif (definition := _functions(owner).get(name)) is not None and _returned_operation(definition) == name:
        target = f"krn.math.{name}"
    else:
        return None
    return target if is_operation(target) else None


def operation_calls(owner: type) -> Iterator[tuple[str, str]]:
    """Each `(method, operation)` for a call `math.<operation>(self, ...)` anywhere in a method of `owner`."""
    for name, definition in _functions(owner).items():
        for node in ast.walk(definition):
            if (operation := _operation_of(node)) is not None:
                yield name, operation
