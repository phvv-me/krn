"""The loop form krn infers: `items(x)` for `items(x.shape[0], ..., x.shape[r - 1])`, a loop over every axis of `x`.

`python -m krn._internals.shortest [--write] PATH...` reports each long form whose tensor's rank its annotation names,
or rewrites it, and `tests/conftest.py` refuses a session that finds one (owner, 2026-12-01: "enforce items(x) instead
of having to pass shape so many times")."""

import ast
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import get_origin

from .. import types
from .dataclass import value

LOG = logging.getLogger(__name__)
RANKS = {"Vector": 1, "Matrix": 2}


@value
class Long:
    """One `items` call that counts every axis of `tensor`, as the bytes `start` to `end` of its file."""

    path: Path
    line: int
    start: int
    end: int
    tensor: str


def _rank(annotation: ast.expr | None) -> int | None:
    """The rank an annotation names, or None.

    `Vector[E]` and the `T.v*` aliases are 1, `Matrix[E]` and `T.m*` 2, and `Tensor[E, L[r]]` is r."""
    match annotation:
        case ast.Subscript(value=base, slice=ast.Tuple(elts=[_, ast.Subscript(slice=ast.Constant(value=int(rank)))])):
            return rank if _name(base) == "Tensor" else None
        case ast.Subscript(value=base):
            return RANKS.get(_name(base))
        case ast.Name() | ast.Attribute():
            if (rank := RANKS.get(_name(annotation))) is not None:
                return rank
            alias = getattr(types, _name(annotation), None)
            origin = get_origin(getattr(alias, "__value__", None))
            return RANKS.get(getattr(origin, "__name__", ""))
    return None


def _name(node: ast.expr) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _counted(call: ast.Call) -> tuple[str, list[int]] | None:
    """The one tensor whose axes an `items` call counts, with the axes in order, or None."""
    owners, axes = set(), []
    for argument in call.args:
        match argument:
            case ast.Subscript(
                value=ast.Attribute(value=ast.Name(id=owner), attr="shape"), slice=ast.Constant(value=int(axis))
            ):
                owners.add(owner)
                axes.append(axis)
            case _:
                return None
    return (owners.pop(), axes) if len(owners) == 1 and not call.keywords else None


def _long(path: Path, node: ast.AST, ranks: Mapping[str, int | None], starts: Sequence[int]) -> Long | None:
    """`node` as a long form, or None.

    A long form is an `items` call that counts each axis of a parameter whose rank its annotation names."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "items"):
        return None
    if (counted := _counted(node)) is None or node.end_lineno is None or node.end_col_offset is None:
        return None
    tensor, axes = counted
    if (rank := ranks.get(tensor)) is None or axes != list(range(rank)):
        return None
    start = starts[node.lineno - 1] + node.col_offset
    end = starts[node.end_lineno - 1] + node.end_col_offset
    return Long(path=path, line=node.lineno, start=start, end=end, tensor=tensor)


def _rewritten(path: Path, found: Sequence[Long]) -> bytes:
    """`path` with each long form of `found` as `items(tensor)`."""
    source = path.read_bytes()
    for long in reversed(found):
        source = source[: long.start] + f"items({long.tensor})".encode() + source[long.end :]
    return source


def longs(path: Path) -> list[Long]:
    """Every `items` call of `path` that counts each axis of a parameter whose rank its annotation names."""
    source = path.read_bytes()
    starts = [0, *(i + 1 for i, byte in enumerate(source) if byte == ord("\n"))]
    functions = (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef))
    found: set[Long] = set()
    for function in functions:
        ranks = {a.arg: _rank(a.annotation) for a in (*function.args.args, *function.args.kwonlyargs)}
        found.update(long for node in ast.walk(function) if (long := _long(path, node, ranks, starts)) is not None)
    return sorted(found, key=lambda long: long.start)


def main(*paths: Path, write: bool = False) -> None:
    """Report each long form under `paths`, or rewrite them with `--write`."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    files = [p for path in paths for p in (sorted(path.rglob("*.py")) if path.is_dir() else [path])]
    found = {path: forms for path in files if (forms := longs(path))}
    for path, forms in found.items():
        if write:
            path.write_bytes(_rewritten(path, forms))
        else:
            LOG.info("%s", "\n".join(f"{path}:{long.line}: items({long.tensor}) counts every axis" for long in forms))
    total = sum(map(len, found.values()))
    LOG.info("%d long forms %s", total, "rewritten" if write else "found")
    if total and not write:
        raise SystemExit(1)


if __name__ == "__main__":
    import cyclopts

    APP = cyclopts.App(
        name="shortest", help="Report, or with --write rewrite, every `items(x.shape[...])` over all of x."
    )
    APP.default(main)
    APP()
