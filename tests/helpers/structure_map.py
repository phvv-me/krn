"""The numbers `roadmap/structure.md` follows: krn's lines, how much of it imports itself in a ring, its caches with no
bound and what the vendor runtimes repeat. `python -m tests.helpers.structure_map`, a part of `krn-fast`, prints them
and fails where one is above `MOST`. An import under `TYPE_CHECKING` counts: a module that needs another's types cannot
be read or replaced without it."""

import ast
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Set
from importlib.util import resolve_name
from pathlib import Path

LOG = logging.getLogger(__name__)
MOST = {"lines": 103_300, "largest cycle": 549, "unbounded caches": 41, "vendor repeats": 34, "roadmap bytes": 200_000}
"""What a number may be at most: lowered with each fall, and raised only when the owner agrees."""
PACKAGE = Path(__file__).parents[2] / "src" / "krn"
ROADMAP = Path(__file__).parents[2] / "roadmap"
UNBOUNDED = frozenset({"cache", "lru_cache(None)", "lru_cache(maxsize=None)"})
VENDORS = ("amd", "apple", "cpu", "intel", "nv")
SHARED_BY = 3


def _imported(path: Path, tree: ast.Module, names: Set[str]) -> Iterator[str]:
    """What the module at `path` imports: a module taken from a package counts, and the package does not."""
    package = ".".join(path.relative_to(PACKAGE.parent).parent.parts)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            yield from (inner if (inner := f"{source}.{alias.name}") in names else source for alias in node.names)


def _largest_cycle(trees: Mapping[Path, ast.Module]) -> int:
    """The most modules that all reach each other."""
    names = {path: _name(path) for path in trees}
    known = set(names.values())
    graph = {names[path]: known.intersection(_imported(path, tree, known)) for path, tree in trees.items()}
    reverse = {name: {other for other in graph if name in graph[other]} for name in graph}
    most, left = 0, set(graph)
    while left:
        start = left.pop()
        ring = _reached(graph, start) & _reached(reverse, start)
        most, left = max(most, len(ring)), left - ring
    return most


def _name(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts).removesuffix(".__init__")


def _reached(graph: Mapping[str, set[str]], start: str) -> set[str]:
    seen, queue = {start}, [start]
    while queue:
        fresh = graph[queue.pop()] - seen
        seen |= fresh
        queue.extend(fresh)
    return seen


def _vendor_repeats(trees: Mapping[Path, ast.Module]) -> int:
    """The function names, dunder methods aside, that `SHARED_BY` or more vendors define."""
    shared = Counter(
        name
        for vendor in VENDORS
        for name in {
            node.name
            for path, tree in trees.items()
            if path.is_relative_to(PACKAGE / "_internals" / vendor)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("__")
        }
    )
    return sum(vendors >= SHARED_BY for vendors in shared.values())


def main() -> None:
    """Log the numbers of this tree, and fail where one grew past `MOST`."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    trees = {path: ast.parse(path.read_text()) for path in sorted(PACKAGE.rglob("*.py"))}
    functions = (node for tree in trees.values() for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))
    decorators = (ast.unparse(each).removeprefix("functools.") for node in functions for each in node.decorator_list)
    found = {
        "lines": sum(len(path.read_text().splitlines()) for path in trees),
        "largest cycle": _largest_cycle(trees),
        "unbounded caches": sum(text in UNBOUNDED for text in decorators),
        "vendor repeats": _vendor_repeats(trees),
        "roadmap bytes": sum(path.stat().st_size for path in ROADMAP.rglob("*") if path.is_file()),
    }
    for name, number in found.items():
        LOG.info("%s\t%d", name, number)
    if grown := [f"{name} is {found[name]}, at most {most}" for name, most in MOST.items() if found[name] > most]:
        raise SystemExit(f"krn grew: {'; '.join(grown)}. Bring it down, or raise `MOST` once the owner agrees.")


if __name__ == "__main__":
    main()
