"""Locate implicit kernel arguments without retaining a Python closure."""

import ast
import copy
import inspect
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import CodeType

from ..frontend.kernel import Kernel
from .source import Module


@dataclass(frozen=True)
class Callback:
    """A source location with free variables supplied as explicit operands."""

    path: Path
    line: int
    column: int
    captures: tuple[str, ...]
    positional: int
    keywords: tuple[str, ...]

    def arguments(self, node: ast.Lambda | ast.FunctionDef) -> ast.arguments:
        """Expose closure cells and evaluated defaults as hidden positional operands."""
        args = copy.copy(node.args)
        positional = [*args.posonlyargs, *args.args]
        leading = [ast.copy_location(ast.arg(arg=name), node) for name in self.captures]
        args.posonlyargs = [*leading, *args.posonlyargs]

        def default(arg: ast.arg) -> ast.expr:
            name = f"default.{arg.arg}"
            value = ast.Name(id=name, ctx=ast.Load()) if name in self.captures else ast.Constant(value=None)
            return ast.copy_location(value, arg)

        args.defaults = [default(arg) for arg in positional[len(positional) - self.positional :]]
        args.kw_defaults = [default(arg) if arg.arg in self.keywords else None for arg in args.kwonlyargs]
        return args

    def __call__(self, *args, **kwargs) -> None:
        raise TypeError("a callback can only run inside a kernel")

    def find(self, module: Module) -> ast.Lambda | ast.FunctionDef:
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Lambda | ast.FunctionDef) and (node.lineno, node.col_offset) == (
                self.line,
                self.column,
            ):
                return node
        raise ValueError(f"callback source changed at {self.path}:{self.line}")


@lru_cache(maxsize=256)
def implicit(
    code: CodeType, positional: int = 0, keywords: tuple[str, ...] = (), absent: tuple[int, ...] = ()
) -> Kernel:
    """Cache only the source identity. Each use binds the current closure cells."""
    path = Path(code.co_filename)
    if code.co_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR | inspect.CO_GENERATOR):
        raise TypeError("kernel callbacks must be synchronous functions without yield")
    try:
        module = Module.read(path)
    except (OSError, SyntaxError) as error:
        raise TypeError("kernel callbacks need readable Python source") from error
    candidates: list[ast.Lambda | ast.FunctionDef] = []
    for node in ast.walk(module.tree):
        if not isinstance(node, ast.Lambda | ast.FunctionDef) or node.lineno != code.co_firstlineno:
            continue
        if isinstance(node, ast.FunctionDef):
            if node.name == code.co_name and not node.decorator_list:
                candidates.append(node)
        elif code.co_name == "<lambda>":
            candidates.append(node)
    if len(candidates) > 1:
        point = next(((line, col) for line, _, col, _ in code.co_positions() if line and col), None)
        if point is not None:
            candidates = [
                n for n in candidates if (n.lineno, n.col_offset) <= point < (n.end_lineno or 0, n.end_col_offset or 0)
            ]
    if len(candidates) != 1:
        raise TypeError(f"cannot identify callback at {path}:{code.co_firstlineno}, use a named function")
    node = candidates[0]
    names = (*code.co_varnames[code.co_argcount - positional : code.co_argcount], *keywords)
    defaults = tuple(f"default.{name}" for i, name in enumerate(names) if i not in absent)
    source = Callback(path, node.lineno, node.col_offset, (*code.co_freevars, *defaults), positional, keywords)
    result = Kernel(source)
    result.name = f"{code.co_name}@{path.name}:{source.line}:{source.column}"
    return result
