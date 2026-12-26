"""The mechanical rules of the example acceptance contract in examples/README.md: A2, A5 and A6.

An AST pass over one example's source, which for a notebook is its code cells in order. A1, A3 and A4 are review and
harness rules and are not read here.
"""

import ast
from dataclasses import dataclass
from pathlib import Path

from ..helpers.notebook_run import read_notebook

LOGGERS = frozenset({"logging", "log", "logger"})
LOG_METHODS = frozenset({"debug", "info", "warning", "warn", "error", "exception", "critical", "log"})
KERNEL_DECORATORS = frozenset({"kernel", "family", "variant"})
BROAD_ERRORS = frozenset({"Exception", "BaseException"})


@dataclass(frozen=True, kw_only=True)
class Violation:
    """One broken rule, at the line that breaks it."""

    path: Path
    line: int
    rule: str
    message: str


def source_of(path: Path) -> str:
    """The text the rules read: a script's file, or the code cells of a notebook in order."""
    if path.suffix != ".ipynb":
        return path.read_text()
    return "\n\n".join(cell.source for cell in read_notebook(path).cells if cell.cell_type == "code") + "\n"


def check(path: Path) -> list[Violation]:
    """Every rule the lint enforces over the example at `path`."""
    return scan(source_of(path), path)


def scan(source: str, path: Path) -> list[Violation]:
    """Every rule the lint enforces over `source`, the text of the example at `path`."""
    tree = ast.parse(source, filename=str(path))
    found = [
        *_unasserted(tree, path),
        *_logged_comparisons(tree, path),
        *_silent_main(tree, path),
        *_broad_excepts(tree, path),
    ]
    return sorted(found, key=lambda violation: violation.line)


def _unasserted(tree: ast.Module, path: Path) -> list[Violation]:
    """A2: an assert, an `assert_*` call or a `refuses` block outside the kernels must check a result."""
    kernels = _kernel_nodes(tree)
    checked = any(
        (isinstance(node, ast.Assert) and not _is_isinstance(node.test))
        or (isinstance(node, ast.Call) and _callee(node).startswith(("assert_", "refuses")))
        for node in ast.walk(tree)
        if id(node) not in kernels
    )
    if checked:
        return []
    message = (
        "no assertion outside kernels: assert or numpy.testing.assert_* must check an output before success is logged"
    )
    return [Violation(path=path, line=1, rule="A2", message=message)]


def _logged_comparisons(tree: ast.Module, path: Path) -> list[Violation]:
    """A2: a comparison passed to a log or print call is printed, not asserted."""
    found: list[Violation] = []
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and (_is_print(call) or _is_logger_call(call))):
            continue
        for argument in call.args:
            if shown := _comparison(argument):
                message = f"a comparison is logged, not asserted: {shown}"
                found.append(Violation(path=path, line=call.lineno, rule="A2", message=message))
    return found


def _silent_main(tree: ast.Module, path: Path) -> list[Violation]:
    """A5: a script that logs under its main guard must configure logging, or its report is lost."""
    guard = next((node for node in tree.body if isinstance(node, ast.If) and _is_main_guard(node.test)), None)
    if guard is None:
        return []
    logs = any(isinstance(node, ast.Call) and _is_logger_method(node) for node in ast.walk(tree))
    configured = any(isinstance(node, ast.Call) and _callee(node) == "basicConfig" for node in ast.walk(tree)) or any(
        isinstance(node, ast.FunctionDef) and any(map(_configures, node.decorator_list)) for node in tree.body
    )
    if not logs or configured:
        return []
    message = "logs but never calls logging.basicConfig, so the report does not print"
    return [Violation(path=path, line=guard.lineno, rule="A5", message=message)]


def _broad_excepts(tree: ast.Module, path: Path) -> list[Violation]:
    """A6: an `except` must name the one error class it expects."""
    found: list[Violation] = []
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler):
            continue
        if handler.type is None:
            message = "a bare except hides the failure; catch the exact error class"
        elif _error_names(handler.type) & BROAD_ERRORS:
            message = "except Exception hides the failure; catch the exact error class"
        else:
            continue
        found.append(Violation(path=path, line=handler.lineno, rule="A6", message=message))
    return found


def _kernel_nodes(tree: ast.Module) -> frozenset[int]:
    """The ids of every node inside a function decorated as a kernel, family or variant."""
    kernels = [
        function
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        and any(_name_of(_decorator_target(decorator)) in KERNEL_DECORATORS for decorator in function.decorator_list)
    ]
    return frozenset(id(node) for function in kernels for node in ast.walk(function))


def _comparison(argument: ast.expr) -> str | None:
    """How a logged argument reads when it is a comparison or a `bool(...)`, else None."""
    if isinstance(argument, ast.Compare):
        return ast.unparse(argument)
    if isinstance(argument, ast.Call) and _callee(argument) == "bool" and argument.args:
        inner = argument.args[0]
        if isinstance(inner, ast.Call):
            return f"bool({ast.unparse(inner.func)}(...))"
        return ast.unparse(argument)
    return None


def _is_print(call: ast.Call) -> bool:
    """Whether a call is the builtin `print`."""
    return isinstance(call.func, ast.Name) and call.func.id == "print"


def _is_logger_call(call: ast.Call) -> bool:
    """Whether a call is a method of the logging module or of a logger named `log` or `logger`."""
    return isinstance(call.func, ast.Attribute) and _name_of(call.func.value) in LOGGERS


def _is_logger_method(call: ast.Call) -> bool:
    """Whether a call emits a record through the logging module or a logger, as opposed to configuring it."""
    return _is_logger_call(call) and _callee(call) in LOG_METHODS


def _configures(decorator: ast.expr) -> bool:
    """Whether `decorator` is `testing.on_each_device`, which configures logging before it runs."""
    return _name_of(decorator) == "on_each_device"


def _is_main_guard(test: ast.expr) -> bool:
    """Whether `test` is `__name__ == "__main__"`."""
    return (
        isinstance(test, ast.Compare)
        and ast.unparse(test.left) == "__name__"
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _is_isinstance(test: ast.expr) -> bool:
    """Whether an assert's test is a plain `isinstance(...)` call, which checks a type and no result."""
    return isinstance(test, ast.Call) and _callee(test) == "isinstance"


def _callee(call: ast.Call) -> str:
    """The name a call invokes: `f` for `f(...)`, `g` for `module.g(...)`."""
    return _name_of(call.func)


def _decorator_target(decorator: ast.expr) -> ast.expr:
    """The expression a decorator names, with the call of `@variant(...)` or `@family(...)` removed."""
    return decorator.func if isinstance(decorator, ast.Call) else decorator


def _name_of(node: ast.expr) -> str:
    """The identifier of a name or attribute: `x` for `x`, `y` for `m.y`, empty for anything else."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return ""


def _error_names(node: ast.expr) -> set[str]:
    """The error classes an `except` clause catches, each of a tuple."""
    if isinstance(node, ast.Tuple):
        return set().union(*(_error_names(element) for element in node.elts))
    return {_name_of(node)}
