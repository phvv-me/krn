from ...compiler.dtypes import PY_INT, Dtype
from ...errors import CaptureError
from ._base import Expr, Span


def _typed_first(name: str, operands: tuple[Expr, ...], span: Span) -> Dtype:
    """The type of the first operand, which a bit or dot function takes from its typed operand: a literal has none."""
    dtype = operands[0].dtype
    if dtype is PY_INT:
        raise CaptureError(span, f"`{name}` takes a typed integer as its first operand: convert it with .to(...)")
    return dtype
