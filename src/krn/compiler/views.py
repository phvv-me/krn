"""What a function does with a name for a part of a tensor, as `row = x[i]` gives one."""

import ast
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache

from .._internals.dataclass import node
from ..constants import SYNTAX
from .binding import own_nodes, walked


@node
class Uses:
    """How a function uses its names.

    added: how often it changes each name by an operator, as `row += 1` does, which writes into the part it stands for.
    changed: the tensors it may write into, by an index, through a name for a part, or in a function that takes them.
    indexed: the names it only indexes, measures or loops over, so that no use needs a whole row as a value.
    stepped: the names it changes with an in-place method, as `row.exp_()` does."""

    added: Mapping[str, int]
    changed: frozenset[str]
    indexed: frozenset[str]
    stepped: frozenset[str]


def root(part: ast.expr) -> str:
    """The name that a chain of indexes and fields starts from, as `x` in `x[i][j]`, or nothing."""
    while isinstance(part, ast.Subscript | ast.Attribute):
        part = part.value
    return part.id if isinstance(part, ast.Name) else ""


@lru_cache(maxsize=SYNTAX)
def uses(fn: ast.FunctionDef) -> Uses:
    """How `fn` uses the names in it."""
    added = Counter(
        item.target.id
        for item in own_nodes(fn)
        if isinstance(item, ast.AugAssign) and isinstance(item.target, ast.Name)
    )
    placed, passed, stepped, stored, sources = set[int](), set[str](), set[str](), {*added}, dict[str, str]()
    for item in walked(fn):
        match item:
            case ast.Subscript(value=base, ctx=context):
                placed.add(id(base))
                stored |= {root(base)} if isinstance(context, ast.Store) else set()
            case ast.Attribute(value=base, attr="shape") | ast.For(iter=ast.Name() as base):
                placed.add(id(base))
            case ast.Call(func=ast.Name(id="enumerate" | "len" | "zip"), args=rows):
                placed |= {id(row) for row in rows}
            case ast.Call(func=ast.Attribute(value=base, attr=step)) if step.endswith("_"):
                stepped.add(root(base))
            case ast.Call(args=given, keywords=named):
                whole = [*given, *(word.value for word in named)]
                passed |= {root(each) for each in whole if isinstance(each, ast.Name | ast.Attribute)}
            case ast.Assign(targets=[ast.Name(id=name)], value=part):
                sources[name] = root(part)
            case ast.Assign(targets=[ast.Tuple(elts=names)], value=ast.Tuple(elts=parts)):
                pairs = zip(names, parts, strict=False)
                sources |= {each.id: root(part) for each, part in pairs if isinstance(each, ast.Name)}
    for _ in sources:
        stored |= {sources[name] for name in stored & sources.keys()}
    read = [each for each in walked(fn) if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Load)]
    return Uses(
        added=added,
        changed=frozenset(stored | (passed - sources.keys())) - {""},
        indexed=frozenset(each.id for each in read) - {each.id for each in read if id(each) not in placed},
        stepped=frozenset(stepped) - {""},
    )
