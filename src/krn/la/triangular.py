"""The lower factor of symmetric positive definite matrices, and the solves with it.

LAUNCH: seconds a queued product costs before its work, near 4 us on an RTX 5080's host.
SHORT: seconds of work below which krn's own tiles finish before a vendor's call.
SIDE: rows of the largest leaf, one block that factors and inverts in shared memory.
TILE: rows and columns of a block of krn's own product.
WIDTH: columns a leaf finishes at a time, and the threads that trade their sums for them."""

from dataclasses import replace
from functools import partial
from math import prod, sqrt

from .. import Blocks, T, Tensor, Vector, block, items, kernel, math, shared_array, warp
from .._internals.arithmetic import ceildiv
from ..facts.targets import CPU, NV
from ..lang.nv import cublas
from ..ops.general import General
from ..ops.held import held
from ..ops.product.kernels import batched_matmul
from ..ops.tiles import launches
from ..types import fp
from ..types.numbers.floating import name_of

LAUNCH = 4e-6
SHORT = 1e-6
SIDE = 128
TILE = 32
WIDTH = 8


def cholesky[F: fp](a: Tensor[F]) -> Tensor[F]:
    """The lower L with a = L Lᵀ, zeros above its diagonal, of a symmetric positive definite matrix or each of a stack.

    It reads the lower triangle alone. A matrix that is not positive definite raises a ValueError that names the pivot
    at which it failed, when the result is read or the device synchronized."""
    _check(a)
    return _factored(a)


def solve_triangular[F: fp](lower: Tensor[F], b: Tensor[F], *, transpose: bool = False) -> Tensor[F]:
    """The X with lower X = b, or with lowerᵀ X = b, for a lower triangular matrix or for each of a stack.

    b is a matrix of right-hand sides (a stack of them for a stack), or one of them less an axis. The upper triangle
    is not read, and a zero on the diagonal raises a ValueError that names it. With L = cholesky(A), A X = B is
    `solve_triangular(L, solve_triangular(L, B), transpose=True)`."""
    _check(lower)
    flat = len(b.shape) == len(lower.shape) - 1
    lead = lower.shape[:-1]
    if b.dtype is not lower.dtype or b.shape[: len(lead)] != lead or len(b.shape) not in (len(lead), len(lead) + 1):
        raise ValueError(f"expected right-hand sides of shape {(*lead, 'k')} and the matrix's type, got {b.shape}")
    return _solved(lower, b.reshape(*b.shape, 1) if flat else b, transpose).reshape(*b.shape)


def _check(a: Tensor) -> None:
    if len(a.shape) not in (2, 3) or a.shape[-1] != a.shape[-2]:
        raise ValueError(f"expected a square matrix or a stack of them, got shape {a.shape}")
    if a.dtype not in (T.f32, T.f64):
        raise TypeError(f"a triangular factor is computed in f32 or f64, not {name_of(a.dtype)}: convert with .to()")


@held
def _factored(a: Tensor) -> Tensor:
    """The factors of a stack.

    After the leaf of rows [first, below) and the panel under it, the r leaves behind update the r ahead, for r the
    lowest set bit of the number of leaves done: the order of the recursive algorithm, with one product a leaf."""
    n = a.shape[-1]
    whole = a.reshape(-1, n, n)
    matrices, device, side = whole.shape[0], a.device, _side(a)
    leaf = _factor[Blocks(matrices, threads=side)]
    out, info = device._empty(a.dtype, matrices, n, n), device._empty(T.i32, matrices)
    if 0 < n <= side and matrices:
        leaf(whole, out, None, info, 0, side=side)
    if n <= side or not matrices:
        return out.reshape(*a.shape)
    rest, inverse = device._empty(a.dtype, matrices, n, n), device._empty(a.dtype, matrices, side, side)
    _split(whole, rest, out)
    for first in range(0, n, side):
        below = min(first + side, n)
        own, under = range(first, below), range(below, n)
        leaf(_cut(rest, own, own), _cut(out, own, own), inverse if under else None, info, first, side=side)
        if under:
            _product(_cut(rest, under, own), inverse, _cut(out, under, own))
            width = below & -below
            behind, ahead = range(below - width, below), under[:width]
            for strip in _strips(ahead, width, whole):
                lines, right = range(strip.start, n), _turned(_cut(out, strip, behind))
                _product(_cut(out, lines, behind), right, _cut(rest, lines, strip), -1.0, 1.0)
    return out.reshape(*a.shape)


@held
def _solved(lower: Tensor, b: Tensor, transpose: bool) -> Tensor:
    """The solutions of a stack: every leaf on the diagonal is inverted in one launch, and the rest is products in the
    order `_factored` takes them, from the last leaf to the first for the transpose."""
    n, columns = b.shape[-2:]
    whole, sides = lower.reshape(-1, n, n), b.reshape(-1, n, columns)
    matrices, device, side = whole.shape[0], lower.device, min(64, _side(lower))
    out = device._empty(lower.dtype, matrices, n, columns)
    if not prod(out.shape):
        return out.reshape(*b.shape)
    leaves, every = ceildiv(n, side), range(columns)
    inverse = device._empty(lower.dtype, leaves * matrices, side, side)
    _invert[Blocks(leaves * matrices, threads=side)](whole, inverse, side=side)
    rest = device._empty(lower.dtype, *sides.shape) if leaves > 1 else sides
    if leaves > 1:
        _copy(sides, rest)
    for first in reversed(range(0, n, side)) if transpose else range(0, n, side):
        below = min(first + side, n)
        own, size = range(first, below), range(below - first)
        at = inverse.view.byte_strides[0] * (first // side * matrices)
        leaf = _cut(_part(inverse, at, matrices), size, size)
        _product(leaf if transpose else _turned(leaf), _cut(rest, own, every), _cut(out, own, every))
        middle = first if transpose else below
        width = middle & -middle
        if 0 < middle < n:
            before, after = range(middle - width, middle), range(middle, min(middle + width, n))
            square = _cut(whole, after, before)
            done, ahead = (after, before) if transpose else (before, after)
            square = _turned(square) if transpose else square
            _product(square, _cut(out, done, every), _cut(rest, ahead, every), -1.0, 1.0)
    return out.reshape(*b.shape)


def _part[F: fp](x: Tensor[F], offset: int, count: int) -> Tensor[F]:
    """`count` matrices of a stack from `offset` bytes on, as a view."""
    view = x.view
    return x._alias(replace(view, shape=(count, *view.shape[1:]), byte_offset=view.byte_offset + offset))


def _cut[F: fp](x: Tensor[F], rows: range, columns: range) -> Tensor[F]:
    """These rows and columns of each matrix of a stack, as a view."""
    view = x.view
    _, down, across = view.byte_strides
    start = view.byte_offset + rows.start * down + columns.start * across
    return x._alias(replace(view, shape=(x.shape[0], len(rows), len(columns)), byte_offset=start))


def _side(a: Tensor) -> int:
    """The rows of a leaf: a power of two that holds the matrix, or the largest one whose square fits shared memory."""
    room = a.device.target.shared_bytes // a.view.itemsize
    sides = [side for side in (8, 16, 32, 64, SIDE) if side * (side + 2 * WIDTH) <= room]
    return next((side for side in sides if side >= a.shape[-1]), sides[-1])


def _strips(ahead: range, depth: int, a: Tensor) -> list[range]:
    """The columns of an update in strips, each of which starts at its own diagonal.

    A strip computes half a square above the diagonal for nothing, so they are as many as make that work and their
    launches cost the same, and none is narrower than four leaves, where a product runs well below its full rate."""
    wasted = a.device.adapter.peak.seconds(a.shape[0] * len(ahead) ** 2 * depth, name_of(a.dtype)) or 0.0
    wide = max(4 * SIDE, ceildiv(ceildiv(len(ahead), max(1, round(sqrt(wasted / LAUNCH)))), TILE) * TILE)
    return [ahead[at : at + wide] for at in range(0, len(ahead), wide)]


def _shorter(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> str | None:
    """krn's tiles for a product the device takes under `SHORT` seconds for at its peak: a vendor's call queues two
    kernels for it and costs the host twice a launch."""
    least = a.device.adapter.peak.seconds(2.0 * prod(out.shape) * a.shape[-1], name_of(a.dtype))
    return "ours" if least is None or least < SHORT else None


@partial(General, prefer=_shorter)
def _product(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> None:
    """out = alpha a @ b + beta out, for each matrix of a stack."""
    count = out.shape[0] * ceildiv(out.shape[1], TILE) * ceildiv(out.shape[2], TILE)
    for first, grid in launches(count, a.device.adapter.limits.max_grid):
        batched_matmul[grid, TILE, TILE, TILE](a, b, out, first, alpha, beta, scaled=alpha != 1, added=beta != 0)


@_product.on(NV, library=True)
def _vendor(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> None:
    cublas.multiply(a, b, out, a.device.launch_stream(), alpha, beta)


def _turned[F: fp](x: Tensor[F]) -> Tensor[F]:
    return x.transpose(0, 2, 1)


@kernel
def _copy[E: T.fp](x: Tensor[E, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    for p, i, j in items(x):
        out[p, i, j] = x[p, i, j]


@kernel
def _split[E: T.fp](a: Tensor[E, T.L[3]], rest: Tensor[E, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    """The lower triangles to work on, and zeros in the upper ones of the result."""
    for p, i, j in items(a):
        if j <= i:
            rest[p, i, j] = a[p, i, j]
        else:
            out[p, i, j] = 0.0


@kernel
def _traded[E: T.fp](sums: list[E], way: T.i32, distance: int) -> list[E]:
    """The half of the sums this lane keeps, plus that half of the lane `distance` away, which keeps the other one."""
    high, half = way & distance != 0, distance * WIDTH
    return [
        math.where(high, sums[half + j], sums[j]) + warp.shfl_xor(math.where(high, sums[j], sums[half + j]), distance)
        for j in range(half)
    ]


@kernel
def _root[E: T.fp](square: E, scale: E) -> E:
    """The square root from an estimate of its reciprocal, with one step of Newton's method."""
    near = square * scale
    return math.fma(math.fma(-near, near, square), scale * 0.5, near)


@kernel
def _factor[E: T.fp](
    a: Tensor[E, T.L[3]],
    out: Tensor[E, T.L[3]],
    inverse: Tensor[E, T.L[3]] | None,
    info: Vector[T.i32],
    corner: T.i32,
    side=64,
) -> None:
    """One matrix of at most `side` rows a block: its factor L, and the transpose of L's inverse.

    `held` keeps L below its diagonal and the inverse's transpose from it on, in squares of `WIDTH` rows. A thread
    stands for a row, and `WIDTH` of them for the squares of their rows: each holds a column of every square, sums the
    products of that column with the pivot rows for all their rows, and trades the sums for those of its own row."""
    matrix = T.i64(block.index().x)
    rank = T.i32(block.thread_rank())
    way = rank % WIDTH
    top = rank - way
    n = T.i32(a.shape[1])
    held = shared_array(a.dtype, side * side)
    rests, diagonal = shared_array(a.dtype, side * WIDTH), shared_array(a.dtype, side * WIDTH)
    trip = min(4, side // WIDTH)
    zero, one = T.f32(0).to(a.dtype), T.f32(1).to(a.dtype)
    for m in range(0, side // WIDTH, trip):
        ks = [(m + t) * WIDTH + way for t in range(trip)]
        read = [a[matrix, min(top + j, n - 1), min(ks[t], n - 1)] for t in range(trip) for j in range(WIDTH)]
        for t in [t for t in range(trip)]:
            for j in [j for j in range(WIDTH)]:
                value = read[t * WIDTH + j] if top + j < n else one if ks[t] == top + j else zero
                held[(rank + (m + t) * block.num_threads()) * WIDTH + j] = value if ks[t] <= top + j else zero
    failed = T.i32(0)
    block.sync()
    for i in range(0, side, WIDTH):
        sums = [zero for _ in range(WIDTH * WIDTH)]
        ahead = [held[rank * WIDTH + j] for j in range(WIDTH)]
        pivots = [held[(i + way) * WIDTH + q] for q in range(WIDTH)]
        for m in range(i // WIDTH):
            mine = [math.where(top >= i or m * WIDTH >= top, each, zero) for each in ahead]
            pivot = pivots
            ahead = [held[(rank + (m + 1) * block.num_threads()) * WIDTH + j] for j in range(WIDTH)]
            pivots = [held[(i + way + (m + 1) * block.num_threads()) * WIDTH + q] for q in range(WIDTH)]
            sums = [math.fma(-mine[j // WIDTH], pivot[j % WIDTH], sums[j]) for j in range(WIDTH * WIDTH)]
        ours = _traded(_traded(_traded(sums, way, 4), way, 2), way, 1)
        for q in [q for q in range(WIDTH)]:
            rests[rank * WIDTH + q] = ours[q] + held[(top + q + i // WIDTH * block.num_threads()) * WIDTH + way]
        block.sync()
        low = [rests[i * WIDTH + j] for j in range(WIDTH * WIDTH)]
        rest = [rests[rank * WIDTH + q] for q in range(WIDTH)]
        line = [zero for _ in range(WIDTH)]
        for q in [q for q in range(WIDTH)]:
            square = low[q * WIDTH + q]
            scale = math.rsqrt(square)
            root = _root(square, scale)
            if failed == 0 and not square > 0:
                failed = i + q + 1
            low = [low[j] * scale if j % WIDTH == q else low[j] for j in range(WIDTH * WIDTH)]
            low = [
                math.fma(-low[j // WIDTH * WIDTH + q], low[j % WIDTH * WIDTH + q], low[j])
                if j % WIDTH > q and j // WIDTH >= j % WIDTH
                else low[j]
                for j in range(WIDTH * WIDTH)
            ]
            here, value = i + q == rank, rest[q] * scale
            line = [
                math.where(here, root, math.where(i + q < rank, value, zero)) if r == q else line[r]
                for r in range(WIDTH)
            ]
            value = math.where(here, scale, value)
            kept = math.where(top == i and i + q < rank, zero, value)
            rest = [math.where(here, zero, rest[r]) if r > q else kept if r == q else rest[r] for r in range(WIDTH)]
            rest = [math.fma(-value, low[r * WIDTH + q], rest[r]) if r > q else rest[r] for r in range(WIDTH)]
        if top == i:
            for q in [q for q in range(WIDTH)]:
                diagonal[rank * WIDTH + q] = line[q]
        for q in [q for q in range(WIDTH)]:
            held[(rank // WIDTH * WIDTH + q + i // WIDTH * block.num_threads()) * WIDTH + rank % WIDTH] = rest[q]
        block.sync()
    own = [diagonal[(top + j) * WIDTH + way] for j in range(WIDTH)]
    for m in range(side // WIDTH):
        k = m * WIDTH + way
        read = [held[(rank + m * block.num_threads()) * WIDTH + j] for j in range(WIDTH)]
        if k < n:
            for j in [j for j in range(WIDTH)]:
                row = top + j
                if row < n:
                    out[matrix, row, k] = math.where(k < top, read[j], math.where(m * WIDTH == top, own[j], zero))
                    if inverse is not None:
                        inverse[matrix, row, k] = math.where(k >= top, read[j], zero)
    if rank == 0:
        if failed != 0 and (corner == 0 or info[matrix] == 0):
            info[matrix] = 1
            raise ValueError(f"matrix {matrix} is not positive definite: its pivot {corner + failed} is not positive")
        elif corner == 0:
            info[matrix] = 0


@_factor.on(CPU)
def _factor_alone[E: T.fp](
    a: Tensor[E, T.L[3]],
    out: Tensor[E, T.L[3]],
    inverse: Tensor[E, T.L[3]] | None,
    info: Vector[T.i32],
    corner: T.i32,
    side=64,
) -> None:
    """The factor and its inverse's transpose, element by element on the block's first thread."""
    matrix = T.i64(block.index().x)
    n = a.shape[1]
    zero, one = T.f32(0).to(a.dtype), T.f32(1).to(a.dtype)
    if block.thread_rank() == 0:
        failed = T.i32(0)
        for j in range(n):
            for i in range(n):
                total = a[matrix, i, j] if i >= j else zero
                for k in range(j):
                    total = math.fma(-out[matrix, i, k], out[matrix, j, k], total)
                if i == j and failed == 0 and not total > 0:
                    failed = T.i32(j + 1)
                out[matrix, i, j] = zero if i < j else math.sqrt(total) if i == j else total / out[matrix, j, j]
        if inverse is not None:
            for j in range(n):
                for i in range(n):
                    total = one if i == j else zero
                    for k in range(j, i):
                        total = math.fma(-out[matrix, i, k], inverse[matrix, j, k], total)
                    inverse[matrix, j, i] = zero if i < j else total / out[matrix, i, i]
        if failed != 0 and (corner == 0 or info[matrix] == 0):
            info[matrix] = 1
            raise ValueError(f"matrix {matrix} is not positive definite: its pivot {corner + failed} is not positive")
        elif corner == 0:
            info[matrix] = 0


@kernel
def _invert[E: T.fp](lower: Tensor[E, T.L[3]], inverse: Tensor[E, T.L[3]], side=64) -> None:
    """The transpose of the inverse of one leaf of a triangular matrix a block, a row of it a thread."""
    matrices, n = lower.shape[0], lower.shape[1]
    matrix, corner = block.index().x % matrices, block.index().x // matrices * side
    row = T.i64(block.thread_rank())
    zero, one = T.f32(0).to(lower.dtype), T.f32(1).to(lower.dtype)
    held = shared_array(lower.dtype, side * side)
    solved = shared_array(lower.dtype, side * side)
    for j in range(side):
        inside = corner + max(row, j) < n
        value = lower[matrix, corner + row, corner + j] if inside and j <= row else one if j == row else zero
        held[j * block.num_threads() + block.thread_rank()] = value
    block.sync()
    for i in range(side):
        total = one if i == row else zero
        for k in range(i):
            if k >= row:
                total = math.fma(-held[k * side + i], solved[k * block.num_threads() + block.thread_rank()], total)
        value = total / held[i * side + i]
        solved[i * block.num_threads() + block.thread_rank()] = value
        inverse[block.index().x, row, i] = value
    if held[row * side + row] == 0:
        raise ValueError(f"matrix {matrix} is singular: its pivot {corner + row + 1} is 0")
