"""The contract of a block: a device function composed where it is called. A block is an ordinary `@kernel` callable, so
its contract is read from what it already declares: a `Tile[dtype, R]` annotation fixes the dtype and the rank of a
tile it takes or returns, and its effects say which buffers it writes and which it reads, and whether it joins a
barrier or a collective. Each composition site checks the call against that contract, and nothing here adds a template
language.
"""

import ast
from collections.abc import Callable, Collection, Mapping
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args, get_origin

from krn._internals.dataclass import value

from ..errors import CaptureError
from ..frontend.blocks import BLOCK_TEMPLATES, BlockKind
from ..types.numbers.floating import FloatingPoint
from ..types.numbers.integer import Integer
from .dtypes import Dtype
from .ir import TileType

if TYPE_CHECKING:
    from .signature import Effects
    from .source import Module

KRN_PACKAGE = Path(__file__).resolve().parents[1]


def unlowered(template: str, dtype: Dtype) -> tuple[str, str] | None:
    """Why the block template `template` over tiles of `dtype` is not lowered yet, with the form that is, or None when
    it is. Integer sums need the checked overflow fold, which the block lowering does not render yet; a reduction's
    working form is its axis form, and a weighted template takes a float operand."""
    if BLOCK_TEMPLATES[template].arithmetic and dtype.is_int:
        reason = "integer sums need the checked overflow fold, which block templates do not render yet"
        if BLOCK_TEMPLATES[template].kind is BlockKind.REDUCE:
            return reason, f"use the axis form x.{template}(axis=...) instead"
        return reason, "convert the operand with .to(T.f32) first"
    return None


# The abstract number sets a tile annotation may name in place of an element type: the set, its name in a refusal, and
# whether a dtype is a member.
NUMBER_SETS = (
    (FloatingPoint, "a float", attrgetter("is_float")),
    (Integer, "an integer", attrgetter("is_int")),
)


@value
class DeclaredTile:
    """A tile a `Tile[dtype, R]` annotation declares. A dtype that names a type parameter, and a rank that is not a
    literal, are None, since each call binds them: the call is checked against the parts that are known, and a rank the
    call binds leaves the shape None."""

    dtype: Dtype | None
    shape: tuple[int | None, ...] | None
    admits: tuple[str, Callable[[Dtype], bool]] | None = None  # an abstract number set: its name, and its membership

    def refusal(self, tile: TileType) -> str | None:
        """Why `tile` does not fit the declaration, as the rest of the sentence, or None when it fits."""
        if self.admits is not None and not self.admits[1](tile.dtype):
            return f"is declared with an element type that is {self.admits[0]}, but holds {tile.dtype}"
        if self.dtype is not None and tile.dtype != self.dtype:
            return f"is declared with dtype {self.dtype}, but holds {tile.dtype}"
        if self.shape is not None and (
            len(self.shape) != len(tile.shape)
            or any(d not in (None, held) for d, held in zip(self.shape, tile.shape, strict=True))
        ):
            return f"is declared with shape {self.shape}, but holds shape {tile.shape}"
        return None


def literal_rank(module: Module, node: ast.expr) -> int | None:
    """The rank that `Tile[dtype, R]` names when R is a literal such as `T.L[2]`, or None when R is a type parameter or
    another expression, which each call binds."""
    try:
        value = module.evaluate(node)
    except CaptureError:
        return None
    literal = get_args(value) if get_origin(value) is Literal else ()
    return literal[0] if len(literal) == 1 and isinstance(literal[0], int) else None


def tile_annotation(
    module: Module, annotation: ast.expr, types: Mapping[str, Dtype], generic: Collection[str]
) -> DeclaredTile | None:
    """The tile that `annotation` declares, or None when it names no tile. `types` binds the type parameters of the
    scope the annotation is read in, and `generic` names the type parameters of the callee that its calls bind."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            parsed = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
        for part in ast.walk(parsed):  # an error in the text points at the string in the file, as `resolve` does
            ast.copy_location(part, annotation)
        return tile_annotation(module, parsed, types, generic)
    if not (
        isinstance(annotation, ast.Subscript) and getattr(module.sketch(annotation.value), "__name__", None) == "Tile"
    ):
        return None
    dtype_node, *dims = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
    free = isinstance(dtype_node, ast.Name) and dtype_node.id in generic and dtype_node.id not in types
    rank = literal_rank(module, dims[0]) if len(dims) == 1 else None
    shape = None if rank is None else (None,) * rank
    named = module.sketch(dtype_node)  # an abstract number set names no element type: the body's type must be a member
    for abstract, name, member in NUMBER_SETS:
        if named is abstract:
            return DeclaredTile(dtype=None, shape=shape, admits=(name, member))
    return DeclaredTile(dtype=None if free else module.dtype(dtype_node, types), shape=shape)


def is_library(module: Module) -> bool:
    """Whether a module is krn's own. The static refusal of a barrier under a runtime `if` applies only to the blocks
    that programs compose, not to krn's group primitives."""
    return module.path.resolve().is_relative_to(KRN_PACKAGE)


def alias_refusal(callee: str, effects: Effects, buffers: Mapping[str, tuple[str, ...]]) -> tuple[str, str] | None:
    """The refusal for a call that binds one buffer to a parameter the block writes and to another it reads or writes,
    as (the later of the two parameters, the message), or None. `buffers` maps each parameter bound to a tensor to its
    buffer, in parameter order."""
    order = list(buffers)
    for name, buffer in buffers.items():
        for written in sorted(effects.writes):
            if written != name and buffers.get(written) == buffer and (name in effects.reads | effects.writes):
                use = "writes" if name in effects.writes else "reads"
                return max(name, written, key=order.index), (
                    f"`{callee}` writes `{written}` and {use} `{name}`, which name the same buffer "
                    f"`{'.'.join(buffer)}`: a block may not alias the buffer it writes; pass a separate buffer"
                )
    return None
