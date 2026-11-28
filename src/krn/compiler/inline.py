"""The fallback path: today's lowering takes no `Scan`, no `Reverse` and no reduction to a scalar, and it stages a tile
collective through barriers that need block-uniform paths. So before it runs, each scan is replaced by its `fallback`,
whose statements are spliced before the statement that holds the scan, each node that carries a `refusal` raises it,
and a tile collective under a path some lanes skip is refused. The IL path never runs this, so it reads the nodes as
capture built them and plans each collective itself."""

from collections.abc import Sequence
from dataclasses import fields, replace
from typing import cast

from ..errors import CaptureError, TargetError
from .exits import check_tile_collectives
from .ir import Expr, Kernel, Node, Reduce, Reverse, Scan, Stmt, TileType, Var

type Child = Node | str | tuple[Child, ...]  # what a field of a node holds that a rewrite can change


def for_lowering(kernel: Kernel) -> Kernel:
    """`kernel` as today's lowering reads it: each scan is its fallback, whose variables the kernel declares."""
    locals_: list[Var] = []
    tiles: list[Var] = []
    body = _block(kernel.body, locals_, tiles)
    lowered = replace(kernel, body=body, locals=(*kernel.locals, *locals_), tiles=(*kernel.tiles, *tiles))
    check_tile_collectives(lowered)
    return lowered


def after_refusal(error: CaptureError, refused: str | None) -> CaptureError:
    """`error`, which today's path raised after the IL path had refused the kernel, with that refusal named first, so a
    report points at the owner of the real refusal. The class stays: a `TargetError` is still one."""
    if refused is None:
        return error
    if isinstance(error, TargetError):
        reason = f"{refused}; today's path then refused too: {error.reason}"
        return TargetError(error.feature, error.target, reason, error.instead, span=error.span)
    return CaptureError(error.span, f"{refused}; today's path then refused too: {error.message}")


def _block(statements: Sequence[Stmt], locals_: list[Var], tiles: list[Var]) -> tuple[Stmt, ...]:
    """The statements with their scans replaced, each one preceded by the statements its scans need."""
    out: list[Stmt] = []
    for statement in statements:
        before: list[Stmt] = []
        rewritten = _node(statement, before, locals_, tiles)
        out += [*before, rewritten]
    return tuple(out)


def _node[N: Node](node: N, before: list[Stmt], locals_: list[Var], tiles: list[Var]) -> N:
    """`node` with each child rewritten; the statements a scan needs go to `before`, the one that holds it."""
    changes: dict[str, Child] = {}
    for item in fields(node):
        value = getattr(node, item.name)
        rewritten = _child(value, before, locals_, tiles)
        if rewritten is not value:
            changes[item.name] = rewritten
    return replace(node, **changes) if changes else node


def _child(value: Child, before: list[Stmt], locals_: list[Var], tiles: list[Var]) -> Child:
    match value:
        case Scan(fallback=None, refusal=refusal) if refusal is not None:
            raise CaptureError(value.span, refusal)
        case Scan(fallback=fallback) if fallback is not None:
            before += _block(fallback.statements, locals_, tiles)
            locals_ += fallback.locals
            tiles += fallback.tiles
            return _child(fallback.result, before, locals_, tiles)
        case Scan():
            raise CaptureError(value.span, "a scan with neither its fallback nor its refusal")
        case Reverse(refusal=refusal) if refusal is not None:
            raise CaptureError(value.span, refusal)
        case Reduce() if not isinstance(value.type, TileType):
            raise CaptureError(
                value.span,
                f"reducing a rank-1 tile to a scalar ({value.op.name.lower()}) is not lowered by this path yet. "
                "Instead: pass keepdims=True, which keeps a tile of one element",
            )
        case Node():
            return _node(value, before, locals_, tiles)
        case tuple():
            if any(isinstance(item, Node) and not isinstance(item, Expr) for item in value):
                # ir holds a tuple with a non-expression node as a statement list, which a walk over fields cannot see
                return _block(cast(Sequence[Stmt], value), locals_, tiles)
            items = tuple(_child(item, before, locals_, tiles) for item in value)
            return value if all(new is old for new, old in zip(items, value, strict=True)) else items
        case _:
            return value
