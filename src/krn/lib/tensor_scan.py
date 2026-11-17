"""The host scans of a device tensor: `softmax`, `cumsum` and `cumprod` over one axis, each in a new device tensor of
its shape. `cumsum` also takes `exclusive`, `reverse` and `where` options, each a scan of its own kernel.

Each op is a library kernel over the middle axis of a rank-3 view (outer, n, inner), as in tensor_reduce: a block owns
one outer row and 64 inner columns, and the host moves the scanned axis to the middle with a transpose, so no bytes
move. Ragged extents need no masking: a tile reduction skips invalid lanes and a store leaves them alone.

A softmax takes three passes over its line: the peak, folded in the working type since the GPU refuses a float16 max;
the sum of e^(x - peak) in the working type; and the normalized write. A cumsum carries each line in the working type,
and one cast converts the partial back to the operand's type. The working type is f32 for a float of at most 32 bits
and the operand's type otherwise, so an integer wraps in its own type.
"""

from collections.abc import Callable

from krn import Tensor, Tiles, block, kernel, math, pipelined, zeros
from krn import types as T
from krn.compiler.dtypes import F32, Dtype, from_sketch, to_sketch
from krn.types.numbers.floating import fp
from krn.types.numbers.integer import u1


@kernel
def peak_middle[E: T.Scalar, A: fp](x: Tensor[E, T.L[3]], peak: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = x[b, 0:1, cols].to(peak.dtype)
    for r in pipelined(x.shape[1], 64):
        total = math.max(total, x[b, r, cols].to(peak.dtype).max(axis=0, keepdims=True))
    peak[b, 0:1, cols] = total


@kernel
def sum_exp_middle[E: T.Scalar, A: fp](x: Tensor[E, T.L[3]], peak: Tensor[A, T.L[3]], total: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    top = peak[b, 0:1, cols]
    acc = zeros(total.dtype, 1, 64)
    for r in pipelined(x.shape[1], 64):
        acc += (x[b, r, cols].to(total.dtype) - top).exp().sum(axis=0, keepdims=True, D=total.dtype)
    total[b, 0:1, cols] = acc


@kernel
def softmax_middle[E: T.Scalar, A: fp](
    x: Tensor[E, T.L[3]],
    peak: Tensor[A, T.L[3]],
    total: Tensor[A, T.L[3]],
    out: Tensor[E, T.L[3]],
) -> None:
    b, cols = block.index().y, block.tile(64)
    top = peak[b, 0:1, cols]
    norm = total[b, 0:1, cols]
    for r in pipelined(x.shape[1], 64):
        out[b, r, cols] = ((x[b, r, cols].to(total.dtype) - top).exp() / norm).to(out.dtype)


@kernel
def cumsum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for r in pipelined(x.shape[1], 1):
        carry += x[b, r, cols].to(out.dtype)
        out[b, r, cols] = carry


@kernel
def cumprod_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64) + 1
    for r in pipelined(x.shape[1], 1):
        carry *= x[b, r, cols].to(out.dtype)
        out[b, r, cols] = carry


@kernel
def exclusive_cumsum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for r in pipelined(x.shape[1], 1):
        out[b, r, cols] = carry
        carry += x[b, r, cols].to(out.dtype)


@kernel
def reverse_cumsum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for k in range(x.shape[1]):
        j = x.shape[1] - 1 - k
        carry += x[b, j : j + 1, cols].to(out.dtype)
        out[b, j : j + 1, cols] = carry


@kernel
def masked_cumsum_middle[E: T.Scalar, A: T.Scalar](
    x: Tensor[E, T.L[3]], keep: Tensor[u1, T.L[3]], out: Tensor[A, T.L[3]]
) -> None:
    b, cols = block.index().y, block.tile(64)
    carry = zeros(out.dtype, 1, 64)
    for r in pipelined(x.shape[1], 1):
        carry += math.where(keep[b, r, cols], x[b, r, cols].to(out.dtype), 0)
        out[b, r, cols] = carry


@kernel
def cast_scan[A: T.Scalar, E: T.Scalar](partial: Tensor[A, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    for r in pipelined(out.shape[1], 64):
        out[b, r, cols] = partial[b, r, cols].to(out.dtype)


def softmax[E: T.Scalar](source: Tensor[E], axis: int) -> Tensor[E]:
    """The softmax of a device float tensor over `axis`, in a new device tensor of its shape and type."""
    element = from_sketch(source.dtype)
    if not element.is_float:
        raise TypeError(f"softmax takes a float tensor, and this tensor is {element}")
    x, order, launch = _scanned(source, axis)
    outer, _, inner = x.shape
    peak = source.device._empty(to_sketch(_working(element)), *(outer, 1, inner))
    total = source.device._empty(to_sketch(_working(element)), *(outer, 1, inner))
    out = source.device._empty(to_sketch(element), *(source.shape[a] for a in order))
    peak_middle(x, peak, launch=launch)
    sum_exp_middle(x, peak, total, launch=launch)
    softmax_middle(x, peak, total, out._reshape(x.shape), launch=launch)
    return _unpermute(out, order)


def cumsum[E: T.Scalar](
    source: Tensor[E],
    axis: int,
    *,
    exclusive: bool = False,
    reverse: bool = False,
    where: Tensor[u1] | None = None,
) -> Tensor[E]:
    """The running sum of a device tensor along `axis`, in a new device tensor of its shape and type. `exclusive` sums
    the elements before each position, `reverse` sums from the end, and `where` sums only the elements it holds, the
    others adding nothing but still taking their running value. The options are not combined: each is one scan."""
    if exclusive and reverse:
        raise TypeError("an exclusive reverse cumsum is not built: take exclusive=True or reverse=True")
    if where is not None and (exclusive or reverse):
        raise TypeError("a masked cumsum takes no exclusive or reverse option: mask the source, or scan it unmasked")
    if where is not None:
        return _scan(source, axis, masked_cumsum_middle, where)
    if reverse:
        return _scan(source, axis, reverse_cumsum_middle)
    return _scan(source, axis, exclusive_cumsum_middle if exclusive else cumsum_middle)


def cumprod[E: T.Scalar](source: Tensor[E], axis: int) -> Tensor[E]:
    """The running product of a device tensor along `axis`, in a new device tensor of its shape and type."""
    return _scan(source, axis, cumprod_middle)


def _scan(source: Tensor, axis: int, scan: Callable[..., None], keep: Tensor | None = None) -> Tensor:
    """`scan` over the rank-3 view of `source` along `axis`, in the working type, then one cast to the operand's type.
    A `keep` mask is read through the same view, so its elements line up with the scanned ones."""
    element = from_sketch(source.dtype)
    x, order, launch = _scanned(source, axis)
    shape = tuple(source.shape[a] for a in order)
    work = _working(element)
    partial = source.device._empty(to_sketch(work), *shape)
    operands = (x,) if keep is None else (x, keep.transpose(*order)._reshape(x.shape))
    scan(*operands, partial._reshape(x.shape), launch=launch)
    if work == element:
        return _unpermute(partial, order)
    out = source.device._empty(to_sketch(element), *shape)
    cast_scan(partial._reshape(x.shape), out._reshape(x.shape), launch=launch)
    return _unpermute(out, order)


def _working(element: Dtype) -> Dtype:
    """The type a scan folds in: f32 for a float of at most 32 bits, the operand's type otherwise."""
    return F32 if element.is_float and element.bits <= 32 else element


def _scanned(source: Tensor, axis: int) -> tuple[Tensor, tuple[int, ...], Tiles]:
    """`source` as a rank-3 (outer, n, inner) view with `axis` in the middle, the axis order that put it there, and
    the launch of one block per outer row and 64 inner columns.
    """
    rank = len(source.shape)
    if not 1 <= rank <= 3:
        raise TypeError(f"scan takes a tensor of rank 1 to 3, and this tensor has rank {rank}")
    if not -rank <= axis < rank:
        raise IndexError(f"axis {axis} is out of range for a tensor of rank {rank}")
    axis %= rank
    kept = [a for a in range(rank) if a != axis]
    order = (*kept[:1], axis, *kept[1:])
    view = source.transpose(*order)
    lifted = {1: (1, *view.shape, 1), 2: (*view.shape, 1), 3: view.shape}[rank]
    outer, _, inner = lifted
    return view._reshape(lifted), order, Tiles((outer, inner), (1, 64))


def _unpermute(result: Tensor, order: tuple[int, ...]) -> Tensor:
    """`result` with its axes back in the source's order: a transpose view, so no bytes move."""
    return result.transpose(*(order.index(a) for a in range(len(order))))
