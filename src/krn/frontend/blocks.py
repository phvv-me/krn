"""The block templates: the named operations that a block subscript applies to every block of a tile, so `x.max[2, 2]()`
takes the maximum of each 2 by 2 block. Each template is declared once here, and capture reads its kind and its admitted
dtypes from this table.
"""

from collections.abc import Callable
from enum import StrEnum, auto
from types import FunctionType

from krn._internals.dataclass import value


class BlockKind(StrEnum):
    REDUCE = auto()  # one element per block, so the result shrinks by the block shape
    KEEP = auto()  # the tile's own shape, one contiguous block at a time: a normalization or a blockwise transform
    WEIGHTED = auto()  # a weighted sum over each window with a second tile: a convolution, valid windows only
    MAP = auto()  # a user function over each block, as a block-shaped tile


@value
class BlockTemplate:
    """`floats` admits only float tiles; `arithmetic` marks a sum-like reduction, whose float result is f32. `function`
    is the device function of a user template made by `block_op`; a built-in template has none."""

    name: str
    kind: BlockKind
    floats: bool = False
    arithmetic: bool = False
    function: FunctionType | None = None


BLOCK_TEMPLATES: dict[str, BlockTemplate] = {
    template.name: template
    for template in (
        BlockTemplate(name="max", kind=BlockKind.REDUCE),
        BlockTemplate(name="min", kind=BlockKind.REDUCE),
        BlockTemplate(name="sum", kind=BlockKind.REDUCE, arithmetic=True),
        BlockTemplate(name="prod", kind=BlockKind.REDUCE, arithmetic=True),
        BlockTemplate(name="mean", kind=BlockKind.REDUCE, floats=True, arithmetic=True),
        BlockTemplate(name="norm", kind=BlockKind.REDUCE, floats=True, arithmetic=True),
        BlockTemplate(name="logsumexp", kind=BlockKind.REDUCE, floats=True, arithmetic=True),
        BlockTemplate(name="softmax", kind=BlockKind.KEEP, floats=True),
        BlockTemplate(name="log_softmax", kind=BlockKind.KEEP, floats=True),
        BlockTemplate(name="conv", kind=BlockKind.WEIGHTED, arithmetic=True),
        BlockTemplate(name="map", kind=BlockKind.MAP),
    )
}


def block_op(*, kind: str) -> Callable[[FunctionType], FunctionType]:
    """Register a device function over `Tile[T, *B]` as a block template, so `x.<name>[...]()` applies it to each block
    as `x.max[...]()` does. Only the reduce kind is built: the function returns one element per block, shaped
    (1, ..., 1). A name that a built-in or another user template holds is refused, and both are named in the error."""
    if kind != BlockKind.REDUCE:
        raise ValueError(f"block_op builds reduce templates only, got kind={kind!r}")

    def register(function: FunctionType) -> FunctionType:
        name, where = function.__name__, f"{function.__module__}.{function.__qualname__}"
        if (existing := BLOCK_TEMPLATES.get(name)) is not None:
            if existing.function is None:
                raise ValueError(f"{name} is a built-in block template, and {where} cannot take that name")
            held = f"{existing.function.__module__}.{existing.function.__qualname__}"
            raise ValueError(f"{name} is already a user block template, {held}, and {where} cannot take that name")
        BLOCK_TEMPLATES[name] = BlockTemplate(name=name, kind=BlockKind.REDUCE, function=function)
        return function

    return register


def pure_name(attribute: str) -> str:
    """The template a method name spells. A user template keeps its whole name, even one that ends in an underscore like
    `range_`; any other trailing underscore marks the in-place form of a built-in, as `max_` does."""
    template = BLOCK_TEMPLATES.get(attribute)
    return attribute if template is not None and template.function is not None else attribute.removesuffix("_")
