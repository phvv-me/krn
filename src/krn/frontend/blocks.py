from enum import StrEnum, auto

from .._internals.dataclass import value


class BlockKind(StrEnum):
    REDUCE = auto()
    KEEP = auto()
    WEIGHTED = auto()


@value
class BlockTemplate:
    """`floats` admits only float tiles; `arithmetic` marks a sum-like reduction, whose float result is f32."""

    name: str
    kind: BlockKind
    floats: bool = False
    arithmetic: bool = False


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
    )
}
