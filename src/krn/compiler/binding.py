"""Python's argument rules for a call to a device function: which argument fills each parameter. The rules decide before
a function is expanded, so a refused call is named at the call with the callee and the argument that breaks them.
"""

import ast
from collections.abc import Sequence

type Source = int | str  # the position of a positional argument, or the name of a keyword argument


class BindingError(Exception):
    """A call that Python's argument rules refuse. The message names the callee and the argument."""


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
    if any(isinstance(value, ast.Constant) and value.value is ... for value in _values(node)):
        return "`...` is a placeholder, not an argument: pass a value, or leave a defaulted parameter out"
    return None


def assign(
    fn: ast.FunctionDef, *, callee: str, positional: int, keywords: Sequence[str], skip: int = 0
) -> list[Source | None]:
    """Where each parameter of `fn`, after its first `skip` (a bound `self`), takes its argument: the index of a
    positional argument, the name of a keyword argument, or None where its default applies. Keyword-only parameters
    take only keywords, positional-only ones only positions."""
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


def _values(node: ast.Call) -> list[ast.expr]:
    return [*node.args, *(keyword.value for keyword in node.keywords)]
