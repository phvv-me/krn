from ...errors import CaptureError, Span
from ._operand_sets import Shape


def _scalars_only(name: str, shape: Shape, span: Span) -> None:
    if shape is not None:
        raise CaptureError(span, f"`{name}` takes scalars: index the tile element and call per element")
