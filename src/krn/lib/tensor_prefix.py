"""Prefix scans of a device vector of any length: sums, products and the affine recurrence, in three launches per level.

Each block of `BLOCK` elements scans its own chunk and writes the chunk's total. The totals are scanned the same way,
and again when there are more than `BLOCK` of them. Then every chunk combines with the scanned total of the chunks
before it. No launch waits on another block inside itself: a block reads only the totals an earlier launch wrote, so
the order is the launch order, which every device keeps. A single-pass decoupled look-back would need acquire and
release ordering between blocks, which krn's atomics express only as relaxed operations with fences, so it is not used.

The options compose as one scan each: `exclusive` keeps the scan before each position, `where` replaces the masked-out
elements by the identity so they add nothing but still take their running value, and `reverse` scans from the end
(reversed, scanned, reversed back). Integers wrap in their own type, as NumPy's cumsum does, and floats add and multiply
in their own type, so a float result differs from the serial one by the rounding of the block order.
"""

from krn import Blocks, Tensor, Vector, cg, grid, kernel
from krn import types as T
from krn.frontend.records import Const

BLOCK = 1024  # the threads of one chunk's block, and the largest block the group scans take


@kernel
def compose(a1, b1, a2, b2):
    """The affine map of two steps: the first (a1, b1), then the second (a2, b2). It is associative, not commutative."""
    return a2 * a1, a2 * b1 + b2


@kernel
def block_scan[E: T.ℝ](
    x: Vector[E], out: Vector[E], totals: Vector[E], identity: E, product: Const[int], exclusive: Const[int]
) -> None:
    """The scan of each block's chunk, and the chunk's inclusive total. `product` is 0 for a sum and 1 for a product;
    `exclusive` writes the scan before each position instead of up to it. A lane past the end reads the first element:
    it sits after every valid lane, so it changes no valid output, and it reaches only the last chunk's total, which no
    later chunk reads."""
    group = cg.this_thread_block()
    i = grid.thread_rank()
    value = x[i] if i < x.shape[0] else x[0]
    operator = cg.times if product != 0 else cg.plus
    before = group.exclusive_scan(value, operator, identity)
    scan = operator(before, value)
    if i < x.shape[0]:
        if exclusive != 0:
            out[i] = before
        else:
            out[i] = scan
    if group.thread_rank() == group.size() - 1:
        totals[grid.block_rank()] = scan


@kernel
def combine_offsets[E: T.ℝ](out: Vector[E], offsets: Vector[E], product: Const[int]) -> None:
    """Each chunk after the first combines with the scanned total of the chunks before it."""
    i = grid.thread_rank()
    chunk = grid.block_rank()
    if i < out.shape[0] and chunk > 0:
        if product != 0:
            out[i] = out[i] * offsets[chunk - 1]
        else:
            out[i] = out[i] + offsets[chunk - 1]


@kernel
def block_affine[E: T.ℝ](
    a: Vector[E], b: Vector[E], out_a: Vector[E], out_b: Vector[E], total_a: Vector[E], total_b: Vector[E]
) -> None:
    """The composed affine map of each block's chunk, element by element, and the chunk's total map."""
    group = cg.this_thread_block()
    i = grid.thread_rank()
    value_a = a[i] if i < a.shape[0] else a[0]
    value_b = b[i] if i < a.shape[0] else b[0]
    prefix_a, prefix_b = group.inclusive_scan_pair(value_a, value_b, compose)
    if i < a.shape[0]:
        out_a[i] = prefix_a
        out_b[i] = prefix_b
    if group.thread_rank() == group.size() - 1:
        total_a[grid.block_rank()] = prefix_a
        total_b[grid.block_rank()] = prefix_b


@kernel
def combine_affine[E: T.ℝ](out_a: Vector[E], out_b: Vector[E], offset_a: Vector[E], offset_b: Vector[E]) -> None:
    """Each chunk after the first applies the map of the chunks before it, first: the local map is applied after it."""
    i = grid.thread_rank()
    chunk = grid.block_rank()
    if i < out_a.shape[0] and chunk > 0:
        local_a = out_a[i]
        out_a[i] = local_a * offset_a[chunk - 1]
        out_b[i] = local_a * offset_b[chunk - 1] + out_b[i]


@kernel
def apply_initial[E: T.ℝ](prefix_a: Vector[E], prefix_b: Vector[E], initial: E, states: Vector[E]) -> None:
    """The state of each step: the prefix map applied to the initial state."""
    i = grid.thread_rank()
    if i < states.shape[0]:
        states[i] = prefix_a[i] * initial + prefix_b[i]


@kernel
def select_identity[E: T.Scalar](x: Vector[E], keep: Vector[T.u1], out: Vector[E], identity: E) -> None:
    """Each element that the mask keeps, and the identity for each that it drops."""
    i = grid.thread_rank()
    if i < x.shape[0]:
        if keep[i]:
            out[i] = x[i]
        else:
            out[i] = identity


@kernel
def reverse_vector[E: T.Scalar](x: Vector[E], out: Vector[E]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[x.shape[0] - 1 - i]


def prefix_sum[E: T.Scalar](
    source: Tensor[E], *, exclusive: bool = False, reverse: bool = False, where: Tensor[T.u1] | None = None
) -> Tensor[E]:
    """The prefix sum of a device vector, in a new device vector of its type: out[i] is the sum of the elements up to
    and including i, or before i with `exclusive`, or from i to the end with `reverse`. With `where`, the elements it
    drops add nothing."""
    return _scan(source, 0, exclusive=exclusive, reverse=reverse, where=where)


def prefix_product[E: T.Scalar](
    source: Tensor[E], *, exclusive: bool = False, reverse: bool = False, where: Tensor[T.u1] | None = None
) -> Tensor[E]:
    """The prefix product of a device vector, with the options of `prefix_sum`; dropped elements multiply by 1."""
    return _scan(source, 1, exclusive=exclusive, reverse=reverse, where=where)


def affine_states[E: T.Scalar](a: Tensor[E], b: Tensor[E], initial: E | int | float) -> Tensor[E]:
    """The states of the recurrence s[i] = a[i] * s[i-1] + b[i] from s[-1] = `initial`, in a new device vector, scanned
    as the composition of the affine maps (a, b) in three launches per level."""
    if len(a.shape) != 1 or a.shape != b.shape:
        raise TypeError(f"an affine scan takes two vectors of one length, and these are {a.shape} and {b.shape}")
    if a.shape[0] == 0:
        raise ValueError("an affine scan takes at least one element, and this vector is empty")
    prefix_a, prefix_b = a.device._empty(a.dtype, a.shape[0]), a.device._empty(a.dtype, a.shape[0])
    _affine_into(a, b, prefix_a, prefix_b)
    states = a.device._empty(a.dtype, a.shape[0])
    apply_initial[a.device](prefix_a, prefix_b, initial, states, launch=Blocks(-(-a.shape[0] // BLOCK), threads=BLOCK))
    return states


def _scan[E: T.Scalar](
    source: Tensor[E], product: int, *, exclusive: bool, reverse: bool, where: Tensor[T.u1] | None
) -> Tensor[E]:
    """One scan of `source`: the drop mask first, then the reversal, the scan and the reversal back."""
    if len(source.shape) != 1:
        raise TypeError(f"a prefix scan takes a vector, and this tensor has rank {len(source.shape)}")
    n = source.shape[0]
    if n == 0:
        raise ValueError("a prefix scan takes at least one element, and this vector is empty")
    identity = 1 if product else 0
    x = source
    if where is not None:
        x = _select(source, where, identity)
    if reverse:
        x = _reversed(x)
    out = source.device._empty(source.dtype, n)
    _scan_into(x, out, product, int(exclusive), identity)
    return _reversed(out) if reverse else out


def _select[E: T.Scalar](source: Tensor[E], keep: Tensor[T.u1], identity: int) -> Tensor[E]:
    if keep.shape != source.shape:
        raise TypeError(
            f"a masked scan takes a mask of the source's length, and these are {keep.shape} and {source.shape}"
        )
    out = source.device._empty(source.dtype, source.shape[0])
    select_identity[source.device](
        source, keep, out, identity, launch=Blocks(-(-source.shape[0] // BLOCK), threads=BLOCK)
    )
    return out


def _reversed[E: T.Scalar](source: Tensor[E]) -> Tensor[E]:
    out = source.device._empty(source.dtype, source.shape[0])
    reverse_vector[source.device](source, out, launch=Blocks(-(-source.shape[0] // BLOCK), threads=BLOCK))
    return out


def _scan_into[E: T.Scalar](source: Tensor[E], out: Tensor[E], product: int, exclusive: int, identity: int) -> None:
    """`out` is the scan of `source`: one block per chunk, then the inclusive scan of the totals, then the combine. The
    totals are always inclusive, since they are the offsets of the chunks after."""
    n = source.shape[0]
    chunks = -(-n // BLOCK)
    totals = source.device._empty(source.dtype, chunks)
    block_scan[source.device](source, out, totals, identity, product, exclusive, launch=Blocks(chunks, threads=BLOCK))
    if chunks > 1:
        offsets = source.device._empty(source.dtype, chunks)
        _scan_into(totals, offsets, product, 0, identity)
        combine_offsets[source.device](out, offsets, product, launch=Blocks(chunks, threads=BLOCK))


def _affine_into[E: T.Scalar](a: Tensor[E], b: Tensor[E], out_a: Tensor[E], out_b: Tensor[E]) -> None:
    """The prefix maps of (a, b) into `out_a` and `out_b`, by the same three launches per level."""
    n = a.shape[0]
    chunks = -(-n // BLOCK)
    total_a, total_b = a.device._empty(a.dtype, chunks), a.device._empty(a.dtype, chunks)
    block_affine[a.device](a, b, out_a, out_b, total_a, total_b, launch=Blocks(chunks, threads=BLOCK))
    if chunks > 1:
        offset_a, offset_b = a.device._empty(a.dtype, chunks), a.device._empty(a.dtype, chunks)
        _affine_into(total_a, total_b, offset_a, offset_b)
        combine_affine[a.device](out_a, out_b, offset_a, offset_b, launch=Blocks(chunks, threads=BLOCK))
