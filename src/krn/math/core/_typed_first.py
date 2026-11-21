from ...compiler.dtypes import PY_INT, Dtype
from ...compiler.ir import Expr
from ...errors import CaptureError, Span


def _typed_first(name: str, operands: tuple[Expr, ...], span: Span) -> Dtype:
    """The type of the first operand, which a bit or dot function takes from its typed operand: a literal has none."""
    dtype = operands[0].dtype
    if dtype is PY_INT:
        raise CaptureError(span, f"`{name}` takes a typed integer as its first operand: convert it with .to(...)")
    return dtype
