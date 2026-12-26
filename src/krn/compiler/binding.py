import ast
from collections.abc import Sequence
from functools import lru_cache

from ..constants import SYNTAX

type Source = int | str


class BindingError(Exception):
    """A call that Python's argument rules refuse. The message names the callee and the argument."""


@lru_cache(maxsize=SYNTAX)
def own_nodes(scope: ast.FunctionDef | ast.For | ast.While) -> tuple[ast.AST, ...]:
    """The nodes of a body, not those of the functions and classes it defines, which run where called."""
    found: list[ast.AST] = []
    pending: list[ast.AST] = list(scope.body)
    while pending:
        found.append(node := pending.pop())
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            pending.extend(ast.iter_child_nodes(node))
    return tuple(found)


@lru_cache(maxsize=SYNTAX)
def walked(fn: ast.FunctionDef) -> tuple[ast.AST, ...]:
    """Every node of `fn`, kept, since a kernel may call one helper thousands of times."""
    return tuple(ast.walk(fn))


def parameters(fn: ast.FunctionDef) -> list[ast.arg]:
    """The parameters of `fn` in the order Python fills them: positional-only, positional-or-keyword, keyword-only."""
    return [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]


def default_values(fn: ast.FunctionDef) -> list[ast.expr | None]:
    """The default of each parameter of `parameters(fn)`, None where a call must give the argument."""
    positional = len(fn.args.posonlyargs) + len(fn.args.args)
    return [None] * (positional - len(fn.args.defaults)) + [*fn.args.defaults, *fn.args.kw_defaults]


def unsupported_call(node: ast.Call) -> str | None:
    """The reason a call's arguments are outside the plain positional and keyword form, or None."""
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        return "unpacking with `*` in a call to a device function is not supported: pass each argument"
    if any(keyword.arg is None for keyword in node.keywords):
        return "unpacking with `**` in a call to a device function is not supported: pass each argument by name"
    if any(isinstance(value, ast.Constant) and value.value is ... for value in arguments(node)):
        return "`...` is a placeholder, not an argument: pass a value, or leave a defaulted parameter out"
    return None


def assign(
    fn: ast.FunctionDef, *, callee: str, positional: int, keywords: Sequence[str], skip: int = 0
) -> list[Source | None]:
    """Where each parameter of `fn`, after its first `skip` (a bound `self`), takes its argument: the index of a
    positional argument, the name of a keyword argument, or None where its default applies."""
    if fn.args.vararg or fn.args.kwarg:
        raise BindingError(
            f"`{callee}` takes `*args` or `**kwargs`, which a device function does not admit: name each one"
        )
    named = parameters(fn)[skip:]
    names = [arg.arg for arg in named]
    fixed = len(fn.args.posonlyargs) + len(fn.args.args) - skip
    posonly = max(len(fn.args.posonlyargs) - skip, 0)
    if positional > fixed:
        raise BindingError(f"`{callee}` takes {fixed} positional arguments, but {positional} were given")
    sources: dict[str, Source] = {names[index]: index for index in range(positional)}
    for keyword in keywords:
        if keyword not in names[posonly:]:
            raise BindingError(f"unexpected argument `{keyword}` to `{callee}`")
        if keyword in sources:
            raise BindingError(f"`{callee}` got multiple values for argument `{keyword}`")
        sources[keyword] = keyword
    defaulted = default_values(fn)[skip:]
    unfilled = [name for name, default in zip(names, defaulted, strict=True) if name not in sources and default is None]
    if unfilled:
        raise BindingError(f"`{callee}` is missing {', '.join(unfilled)}")
    return [sources.get(name) for name in names]


def arguments(node: ast.Call) -> list[ast.expr]:
    """What a call passes, by position and by name."""
    return [*node.args, *(keyword.value for keyword in node.keywords)]
