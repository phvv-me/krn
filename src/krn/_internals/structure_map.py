"""The numbers `roadmap/structure.md` follows from one campaign to the next: how much of krn imports itself in a ring,
which caches have no bound, what the vendor runtimes repeat, and the largest units.

`python -m krn._internals.structure_map` prints them for this tree, one a line, and fails where one is above `MOST`. It
is part of `krn-fast`. An import under `TYPE_CHECKING` counts: a module that needs another's types cannot be read or
replaced without it."""

import ast
import logging
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set
from functools import cached_property
from importlib.util import resolve_name
from pathlib import Path

from .comments import sources
from .dataclass import value

LOG = logging.getLogger(__name__)
MOST = {"lines": 154_785, "largest cycle": 664, "unbounded caches": 59, "vendor repeats": 36}
"""What a number may be at most: lowered with each fall, and raised only when the owner agrees."""
PACKAGE = Path(__file__).parents[1]
UNBOUNDED = frozenset({"cache", "lru_cache(None)", "lru_cache(maxsize=None)"})
VENDORS = frozenset({"amd", "apple", "cpu", "intel", "nv"})
SHARED_BY = 3

type Graph = Mapping[str, Set[str]]


@value
class _Module:
    """One module of krn, by its path."""

    path: Path

    @cached_property
    def decorators(self) -> list[str]:
        """Every decorator of its functions, as written."""
        return [ast.unparse(decorator) for function in self.functions for decorator in function.decorator_list]

    @cached_property
    def functions(self) -> list[ast.FunctionDef]:
        return [node for node in self.nodes if isinstance(node, ast.FunctionDef)]

    @cached_property
    def name(self) -> str:
        """Its dotted name; a package goes by its folder's."""
        return ".".join(self.path.relative_to(PACKAGE.parent).with_suffix("").parts).removesuffix(".__init__")

    @cached_property
    def nodes(self) -> list[ast.AST]:
        return list(ast.walk(ast.parse(self.path.read_text())))

    @cached_property
    def units(self) -> list[tuple[int, str]]:
        """The lines and the name of each class and each function."""
        return [
            ((node.end_lineno or node.lineno) - node.lineno + 1, f"{self.name}.{node.name}")
            for node in self.nodes
            if isinstance(node, ast.ClassDef | ast.FunctionDef)
        ]

    @cached_property
    def vendor(self) -> str:
        """The vendor whose runtime it belongs to, empty for the others."""
        folder = self.name.removeprefix("krn._internals.").split(".")[0]
        return folder if folder in VENDORS else ""

    def _taken(self, node: ast.ImportFrom, names: Set[str]) -> set[str]:
        package = self.name if self.path.stem == "__init__" else self.name.rpartition(".")[0]
        source = resolve_name("." * node.level + (node.module or ""), package)
        inner = (f"{source}.{alias.name}" for alias in node.names)
        return {name if name in names else source for name in inner}

    def imported(self, names: Set[str]) -> Set[str]:
        """The modules among `names` that it imports.

        A module taken from a package counts, and the package does not."""
        plain = (node.names for node in self.nodes if isinstance(node, ast.Import))
        taken = (self._taken(node, names) for node in self.nodes if isinstance(node, ast.ImportFrom))
        return {alias.name for aliases in plain for alias in aliases}.union(*taken) & names - {self.name}


def _cycles(graph: Graph) -> Iterator[set[str]]:
    """The modules in groups whose members all reach each other."""
    reverse: dict[str, set[str]] = defaultdict(set)
    for name, target in ((name, target) for name, targets in graph.items() for target in targets):
        reverse[target].add(name)
    left = set(graph)
    while left:
        start = left.pop()
        ring = _reached(graph, start) & _reached(reverse, start)
        left -= ring
        yield ring


def _main() -> None:
    """Print the map of this tree, and fail where a number grew past `MOST`."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    modules = [_Module(path=path) for path in sources(PACKAGE) if path.suffix == ".py"]
    units = sorted((unit for module in modules for unit in module.units), reverse=True)
    found = _measured(modules)
    for name, number in (found | {unit: lines for lines, unit in units[:5]}).items():
        LOG.info("%s\t%d", name, number)
    if grown := [f"{name} is {found[name]}, at most {most}" for name, most in MOST.items() if found[name] > most]:
        raise SystemExit(f"krn grew: {'; '.join(grown)}. Bring it down, or raise `MOST` once the owner agrees.")


def _measured(modules: Sequence[_Module]) -> dict[str, int]:
    names = {module.name for module in modules}
    decorators = (text.removeprefix("functools.") for module in modules for text in module.decorators)
    return {
        "modules": len(modules),
        "lines": sum(len(module.path.read_text().splitlines()) for module in modules),
        "largest cycle": max(map(len, _cycles({module.name: module.imported(names) for module in modules}))),
        "unbounded caches": sum(text in UNBOUNDED for text in decorators),
        "vendor repeats": _vendor_repeats(modules),
    }


def _reached(graph: Graph, start: str) -> set[str]:
    seen, queue = {start}, [start]
    while queue:
        fresh = set(graph.get(queue.pop(), ())) - seen
        seen |= fresh
        queue.extend(fresh)
    return seen


def _vendor_repeats(modules: Sequence[_Module]) -> int:
    """The function names, dunder methods aside, that `SHARED_BY` or more vendors define."""
    owned = {(function.name, module.vendor) for module in modules if module.vendor for function in module.functions}
    shared = Counter(name for name, _ in owned if not name.startswith("__"))
    return sum(vendors >= SHARED_BY for vendors in shared.values())


if __name__ == "__main__":
    _main()
