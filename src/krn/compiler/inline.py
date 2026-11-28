from dataclasses import fields

from ..errors import CaptureError, TargetError
from .exits import check_tile_collectives
from .ir import Kernel, Node, Reduce, Reverse, Scan, TileType

type Child = Node | str | tuple[Child, ...]


def for_lowering(kernel: Kernel) -> Kernel:
    """`kernel` for a backend that prints its own source, which refuses by name the forms only the IL path builds: a
    scan, a reversal, and a reduction of a rank-1 tile to a scalar."""
    _refuse(kernel.body)
    check_tile_collectives(kernel)
    return kernel


def after_refusal(error: CaptureError, refused: str | None) -> CaptureError:
    """`error`, which today's path raised after the IL path had refused the kernel, with that refusal named first, so a
    report points at the owner of the real refusal. The class stays: a `TargetError` is still one."""
    if refused is None:
        return error
    if isinstance(error, TargetError):
        reason = f"{refused}; today's path then refused too: {error.reason}"
        return TargetError(error.feature, error.target, reason, error.instead, span=error.span)
    return CaptureError(error.span, f"{refused}; today's path then refused too: {error.message}")


def _refuse(value: Child) -> None:
    match value:
        case Scan():
            raise CaptureError(value.span, "a scan along an axis of a tile is built on the IL path only")
        case Reverse(refusal=refusal) if refusal is not None:
            raise CaptureError(value.span, refusal)
        case Reduce() if not isinstance(value.type, TileType):
            raise CaptureError(
                value.span,
                f"reducing a rank-1 tile to a scalar ({value.op.name.lower()}) is not lowered by this path yet. "
                "Instead: pass keepdims=True, which keeps a tile of one element",
            )
        case Node():
            for item in fields(value):
                _refuse(getattr(value, item.name))
        case tuple():
            for item in value:
                _refuse(item)
