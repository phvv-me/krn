"""Where a registered body is: its definition in its file, the closure of source it reaches, and the function a callee
expression names in the caller's namespace. Kept apart from the operation core, which is about rows and keys."""

import ast
import hashlib
from importlib import import_module
from pathlib import Path
from types import FunctionType

from krn.compiler.dtypes import Sketch
from krn.compiler.source import Location, Module, first_line, location_of, plain, runtime_module, source_closure
from krn.errors import CaptureError, Span


def definition_at(site: Location, name: str) -> tuple[Module, ast.FunctionDef]:
    """The module and the definition named `name` that starts at `site`: the one place a body is read from. A registered
    body that no longer starts there was edited since it was registered (m-6), which is the message `verify` gives."""
    module = Module.read(Path(site[0]))
    for node in ast.walk(module.tree):
        if isinstance(node, ast.FunctionDef) and node.name == name and first_line(node) == site[1]:
            return module, node
    raise CaptureError(
        Span(site[0], site[1], 1), f"`{name}` was edited after it was registered: re-register or restart"
    )


def definition_of(function: FunctionType) -> tuple[Module, ast.FunctionDef]:
    return definition_at(location_of(function), function.__name__)


def named_function(dotted: str) -> FunctionType:
    """The function a dotted name spells, such as `krn.math.exp`, behind an operation form. The module is imported when
    it is first named, so a class can name an operation without importing the module that defines it at load time."""
    module, _, name = dotted.rpartition(".")
    return plain(getattr(import_module(module), name))


def closure_digest(site: Location) -> str:
    """The digest of every source the body at `site` reaches: its file and the user files it imports, transitively.
    It is empty when the body's file has no source text (exec text, a notebook cell), so its edits cannot be checked."""
    closure = source_closure(Path(site[0]))
    if dict(closure).get(site[0], "missing") == "missing":
        return ""
    return hashlib.sha256(repr(closure).encode()).hexdigest()


def named_object(module: Module, callee: ast.expr) -> Sketch | None:
    """The object a callee names in `module`'s namespace, of any type: a name, or an attribute chain such as
    `holder.made` or `Holder.method_body`. None when the namespace holds no such object."""
    namespace = runtime_module(module.file)
    if namespace is None:
        return None
    return plain(_lookup(namespace, callee))


def function_named(module: Module, callee: ast.expr) -> FunctionType | None:
    """The plain function a callee names in `module`'s namespace. None when the namespace holds no such object, or the
    object is not a function."""
    function = named_object(module, callee)
    return function if isinstance(function, FunctionType) else None


def _lookup(namespace: Sketch, callee: ast.expr) -> Sketch | None:
    match callee:
        case ast.Name(id=name):
            return getattr(namespace, name, None)
        case ast.Attribute(value=base, attr=attr):
            owner = _lookup(namespace, base)
            return None if owner is None else getattr(owner, attr, None)
    return None
