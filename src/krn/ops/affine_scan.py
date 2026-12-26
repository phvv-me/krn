from .. import Blocks, Tensor, Vector, cg, grid, kernel
from .. import types as T

BLOCK = 1024


@kernel
def compose[E: T.ℝ](a1: E, b1: E, a2: E, b2: E) -> tuple[E, E]:
    """The affine map of two steps: the first (a1, b1), then the second (a2, b2). It is associative, not commutative."""
    return a2 * a1, a2 * b1 + b2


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


def affine_states[E: T.Scalar](a: Tensor[E], b: Tensor[E], initial: E | int | float) -> Tensor[E]:
    """The states of the recurrence s[i] = a[i] * s[i-1] + b[i] from s[-1] = `initial`, in a new device vector, scanned
    as the composition of the affine maps (a, b) in three launches per level."""
    if len(a.shape) != 1 or a.shape != b.shape:
        raise TypeError(f"an affine scan takes two vectors of one length, and these are {a.shape} and {b.shape}")
    if a.shape[0] == 0:
        raise ValueError("an affine scan takes at least one element, and this vector is empty")
    prefix_a, prefix_b = a.device._empty(a.dtype, a.shape[0]), a.device._empty(a.dtype, a.shape[0])
    states = a.device._empty(a.dtype, a.shape[0])
    with a.device:
        _affine_into(a, b, prefix_a, prefix_b)
        apply_initial(prefix_a, prefix_b, initial, states, launch=Blocks(-(-a.shape[0] // BLOCK), threads=BLOCK))
    return states


def _affine_into[E: T.Scalar](a: Tensor[E], b: Tensor[E], out_a: Tensor[E], out_b: Tensor[E]) -> None:
    """The prefix maps of (a, b) into `out_a` and `out_b`, by the same three launches per level."""
    n = a.shape[0]
    chunks = -(-n // BLOCK)
    total_a, total_b = a.device._empty(a.dtype, chunks), a.device._empty(a.dtype, chunks)
    block_affine(a, b, out_a, out_b, total_a, total_b, launch=Blocks(chunks, threads=BLOCK))
    if chunks > 1:
        offset_a, offset_b = a.device._empty(a.dtype, chunks), a.device._empty(a.dtype, chunks)
        _affine_into(total_a, total_b, offset_a, offset_b)
        combine_affine(out_a, out_b, offset_a, offset_b, launch=Blocks(chunks, threads=BLOCK))
