"""Normalize attention operands to batch, head, sequence and feature views."""

from ... import Tensor
from ...la.sparse import Coo, PackedRows
from ...types import bf16, f16, f32, u1
from .. import modifiers
from ..held import held
from ..modifiers import Function, Modifier
from .constants import LOWEST
from .jagged import jagged
from .segments import Segments
from .sparse import dispatch, standard


def _split(x: Tensor, count: int) -> tuple[Tensor, ...]:
    """Unstack a contiguous leading QKV or KV axis as views."""
    if len(x.shape) not in (3, 4, 5) or x.shape[0] != count:
        raise ValueError(f"attn expects a leading axis of {count} stacked tensors, got {x.shape}")
    view = x.view
    step, *strides = view.element_strides
    if not x.layout.row_major or not x.layout.contiguous:
        raise ValueError("attn stacked inputs need contiguous row-major storage")
    return tuple(x._alias(view.compose(x.shape[1:], tuple(strides), i * step)) for i in range(count))


def _unpack(
    q: Tensor | tuple[Tensor, Tensor, Tensor], k: Tensor | tuple[Tensor, Tensor] | None, v: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    if isinstance(q, Tensor) and k is None and v is None:
        q, k, v = _split(q, 3)
    elif isinstance(q, Tensor) and isinstance(k, Tensor) and v is None:
        k, v = _split(k, 2)
    elif isinstance(q, tuple) and len(q) == 3 and k is None and v is None:
        q, k, v = q
    elif isinstance(k, tuple) and len(k) == 2 and v is None:
        k, v = k
    if not isinstance(q, Tensor) or not isinstance(k, Tensor) or not isinstance(v, Tensor):
        raise TypeError("attn expects separate, tuple or stacked QKV or Q and KV")
    return q, k, v


def _four(x: Tensor) -> Tensor:
    return x if len(x.shape) == 4 else x.reshape(*(1,) * (4 - len(x.shape)), *x.shape)


def _table(name: str, x: Tensor, shape: tuple[int, ...]) -> Tensor:
    if not isinstance(x, Tensor) or not 2 <= len(x.shape) <= 4:
        raise TypeError(f"attn {name} must be a rank 2, 3 or 4 tensor")
    if x.dtype not in ((u1,) if name == "mask" else (f16, bf16, f32)):
        raise TypeError(
            "attn mask needs boolean values" if name == "mask" else "attn bias needs f16, bf16 or f32 values"
        )
    table = _four(x)
    if any(n not in (1, limit) for n, limit in zip(table.shape, shape, strict=True)):
        raise ValueError(f"attn {name} shape {x.shape} cannot broadcast to {shape}")
    return table


def attn[S, M](
    q: Tensor | tuple[Tensor, Tensor, Tensor],
    k: Tensor | tuple[Tensor, Tensor] | None = None,
    v: Tensor | None = None,
    *,
    segments: Segments | None = None,
    mask: PackedRows | Coo | Tensor | Function[M] | None = None,
    bias: Tensor | None = None,
    causal: bool = False,
    scale: float | None = None,
    score_mod: Function[S] | None = None,
    mask_mod: Function[M] | None = None,
    lanes: int | None = None,
    key_tile: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Attend over [..., sequence, features] or packed [tokens, heads, features] with segments.
    The result goes into `out` when it is given: a tensor of the result's shape and type, which the call returns."""
    given = () if out is None else (out,)
    if (
        segments is bias is scale is score_mod is mask_mod is lanes is key_tile is out is None
        and type(causal) is bool
        and isinstance(q, Tensor)
        and isinstance(k, Tensor)
        and isinstance(v, Tensor)
    ):
        if mask is not None and not causal and isinstance(mask, PackedRows):
            return _packed_inputs(q, k, v, mask)
        if mask is None and len(q.shape) == len(k.shape) == len(v.shape) == 4 and q.shape[1] == k.shape[1]:
            return standard(q, k, v, causal)
    q, k, v = _unpack(q, k, v)
    if type(causal) is not bool:
        raise TypeError("attn causal must be a bool")
    if scale is not None:
        if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not LOWEST <= scale <= -LOWEST:
            raise ValueError("attn scale must be a finite f32 number")
        scale = float(scale)
    if mask is not None and not isinstance(mask, PackedRows | Coo | Tensor):
        if mask_mod is not None:
            raise TypeError("pass a predicate as mask or mask_mod, not both")
        mask_mod, mask = mask, None
    if score_mod is not None:
        score_mod = modifiers.bind(score_mod)
    if mask_mod is not None:
        mask_mod = modifiers.bind(mask_mod)
    if segments is not None:
        if mask is not None or bias is not None or key_tile is not None:
            raise ValueError("segments accept score and mask functions, without table masks, bias or key_tile")
        return jagged(q, k, v, segments, causal, scale, score_mod, mask_mod, lanes, out)
    apply = _packed_inputs if isinstance(mask, PackedRows) else _normalize
    return apply(q, k, v, mask, bias, causal, scale, score_mod, mask_mod, lanes, key_tile, *given)


def _normalize[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: PackedRows | Coo | Tensor | Modifier[M] | None,
    bias: Tensor | None = None,
    causal: bool = False,
    scale: float | None = None,
    score_mod: Modifier[S] | None = None,
    mask_mod: Modifier[M] | None = None,
    lanes: int | None = None,
    key_tile: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    rank = len(q.shape)
    if rank not in (2, 3, 4) or len(k.shape) != rank or len(v.shape) != rank:
        raise ValueError("attn needs Q, K and V of the same rank (2, 3 or 4)")
    if out is not None and len(out.shape) != rank:
        raise ValueError(f"attn `out` has {len(out.shape)} axes, and Q, K and V have {rank}")
    q, k, v = _four(q), _four(k), _four(v)
    shape = (*q.shape[:3], k.shape[2])
    keep = None
    if isinstance(mask, Tensor):
        keep, mask = _table("mask", mask, shape), None
    if mask is not None and not isinstance(mask, (PackedRows, Coo)):
        raise TypeError("attn mask must be a boolean tensor, a packed pattern or a predicate")
    if bias is not None:
        bias = _table("bias", bias, shape)
    result = dispatch(
        q,
        k,
        v,
        mask,
        score_mod,
        mask_mod,
        lanes,
        key_tile=key_tile,
        keep=keep,
        bias=bias,
        scale=scale,
        triangular=causal,
        grouped=q.shape[1] != k.shape[1],
        out=None if out is None else _four(out),
    )
    if out is not None:
        return out
    return result if rank == 4 else result.reshape(*result.shape[4 - rank :])


_packed_inputs = held(_normalize)
