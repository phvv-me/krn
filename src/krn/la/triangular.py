"""The lower factor of symmetric positive definite matrices, and the solves with it.

LAUNCH: seconds a queued product costs before its work, near 4 us on an RTX 5080's host.
SHORT: seconds of work below which krn's own tiles may finish before a vendor's call.
SIDE: rows of the largest leaf, which one block factors in shared memory.
TILE: rows and columns of a block of krn's own product, by which panels and strips are cut.
WIDTH: columns a leaf finishes at a time, and the threads that trade their sums for them."""

from dataclasses import replace
from math import prod, sqrt

from .. import Blocks, T, Tensor, Vector, block, items, kernel, math, shared_array, warp
from .._internals.arithmetic import ceildiv
from ..facts.targets import CPU
from ..ops.held import held
from ..ops.product.stacks import stacked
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

    The leaf of rows [first, below) also gives the panel under it, or where that is too tall (`_tail`) its inverse for
    a product that gives it. Then the r leaves behind update the r ahead, for r the lowest set bit of the number of
    leaves done: the order of the recursive algorithm, with one product a leaf."""
    n = a.shape[-1]
    whole = a.reshape(-1, n, n)
    matrices, device, side = whole.shape[0], a.device, _side(a)
    out, info = device._empty(a.dtype, matrices, n, n), device._empty(T.i32, matrices)
    if 0 < n <= side and matrices:
        _factor[Blocks(matrices, threads=side)](whole, out, None, info, 0, side=side)
    if n <= side or not matrices:
        return out.reshape(*a.shape)
    rest, inverse = device._empty(a.dtype, matrices, n, n), device._empty(a.dtype, matrices, side, side)
    tail, reach = _tail(whole, side)
    _split(whole, rest, out)
    for first in range(0, n, side):
        below = min(first + side, n)
        own, under = range(first, below), range(below, n)
        carried = tail if 0 < len(under) <= reach else 0
        blocks, lines = matrices * max(1, ceildiv(len(under), carried or n)), range(first, n if carried else below)
        turned = inverse if len(under) > reach else None
        _factor[Blocks(blocks, threads=side + carried)](
            _cut(rest, lines, own), _cut(out, lines, own), turned, info, first, side=side, tail=carried
        )
        if turned is not None:
            _product(_cut(rest, under, own), turned, _cut(out, under, own))
        if under:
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
    inverse = device._empty(lower.dtype, matrices, leaves * side, side)
    _invert[Blocks(leaves * matrices, threads=side)](whole, inverse, side=side)
    rest = device._empty(lower.dtype, *sides.shape) if leaves > 1 else sides
    if leaves > 1:
        _copy(sides, rest)
    for first in reversed(range(0, n, side)) if transpose else range(0, n, side):
        below = min(first + side, n)
        own = range(first, below)
        leaf = _cut(inverse, own, range(below - first))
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


def _cut[F: fp](x: Tensor[F], rows: range, columns: range) -> Tensor[F]:
    """These rows and columns of each matrix of a stack, as a view."""
    view = x.view
    _, down, across = view.byte_strides
    start = view.byte_offset + rows.start * down + columns.start * across
    return x._alias(replace(view, shape=(x.shape[0], len(rows), len(columns)), byte_offset=start))


def _side(a: Tensor) -> int:
    """The rows of a leaf: a power of two that holds the matrix, or the largest one that leaves shared memory room for
    a tile of the rows below it."""
    room = a.device.target.shared_bytes // a.view.itemsize
    sides = [side for side in (8, 16, 32, 64, SIDE) if side * (side + TILE + WIDTH) <= room]
    return next((side for side in sides if side >= a.shape[-1]), sides[-1])


def _tail(a: Tensor, side: int) -> tuple[int, int]:
    """The rows below a leaf that one block takes, and how many a launch takes with a block a compute unit.

    A block takes as few whole tiles as reach the last row, or as many rows as shared memory holds, and none where it
    is one thread."""
    target, limits = a.device.target, a.device.adapter.limits
    room = target.shared_bytes // a.view.itemsize // side // WIDTH * WIDTH - side - WIDTH
    units = (limits.compute_units or 1) // a.shape[0] if target.warp_size > 1 else 0
    least = ceildiv(ceildiv(a.shape[-1] - side, max(1, units)), TILE) * TILE
    tail = min(least, room, (limits.max_threads_per_block or 1024) - side)
    return tail, tail * units


def _strips(ahead: range, depth: int, a: Tensor) -> list[range]:
    """The columns of an update in strips, each of which starts at its own diagonal.

    A strip computes half a square above the diagonal for nothing, so they are as many as make that work and their
    launches cost the same, and none is narrower than four leaves, where a product runs well below its full rate."""
    wasted = a.device.adapter.peak.seconds(a.shape[0] * len(ahead) ** 2 * depth, name_of(a.dtype)) or 0.0
    wide = max(4 * SIDE, ceildiv(ceildiv(len(ahead), max(1, round(sqrt(wasted / LAUNCH)))), TILE) * TILE)
    return [ahead[at : at + wide] for at in range(0, len(ahead), wide)]


def _product(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> None:
    """out = alpha a @ b + beta out for each matrix of a stack.

    krn's tiles take one at most two tiles deep or wide that lasts under `SHORT` seconds at the device's peak: a
    vendor's call queues two kernels for it and costs the host twice a launch, but ends a larger one first."""
    least = a.device.adapter.peak.seconds(2.0 * prod(out.shape) * a.shape[-1], name_of(a.dtype))
    short = min(b.shape[1:]) <= 2 * TILE and (least is None or least < SHORT)
    (stacked.portable if short else stacked)(a, b, out, alpha, beta)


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
def _report(info: Vector[T.i32], matrix: T.i64, corner: T.i32, failed: T.i32, last: bool) -> None:
    """Keep a matrix's first pivot that is not positive, and raise for it in the last leaf: a launch that may raise
    costs a device two copies more."""
    pivot = T.i32(0) if corner == 0 else info[matrix]
    pivot = corner + failed if pivot == 0 and failed != 0 else pivot
    info[matrix] = pivot
    if last and pivot != 0:
        raise ValueError(f"matrix {matrix} is not positive definite: its pivot {pivot} is not positive")


@kernel
def _square[E: T.fp](held: Vector[E], place: T.i32, m: T.i32) -> list[E]:
    """What the thread at `place` holds of the squares in block column `m`: a column of one, a value a row."""
    return [held[(place + m * block.num_threads()) * WIDTH + j] for j in range(WIDTH)]


@kernel
def _own[E: T.fp](held: Vector[E], rank: T.i32, i: T.i32, m: T.i32, dual: bool) -> list[E]:
    """That of a thread's own rows, for the pivots at `i`. With the inverse, a row that is done holds it from its
    diagonal on, and what it holds of L before that takes no part."""
    top, read = rank // WIDTH * WIDTH, _square(held, rank, m)
    return [math.where(top >= i or m * WIDTH >= top, each, 0.0) for each in read] if dual else read


@kernel
def _taken[E: T.fp](sums: list[E], mine: list[E], pivot: list[E]) -> list[E]:
    """The sums of a group's rows and the pivot rows, less the products of one column of theirs."""
    return [math.fma(-mine[j // WIDTH], pivot[j % WIDTH], sums[j]) for j in range(WIDTH * WIDTH)]


@kernel
def _factor[E: T.fp](
    a: Tensor[E, T.L[3]],
    out: Tensor[E, T.L[3]],
    inverse: Tensor[E, T.L[3]] | None,
    info: Vector[T.i32],
    corner: T.i32,
    side=64,
    tail=0,
) -> None:
    """The factor L of the first `side` rows a block, and `tail` of the rows under them or the transpose of its inverse.

    Every block of a matrix factors the same first rows, so the panel needs no other launch. `held` keeps L below its
    diagonal and the inverse's transpose from it on, in squares of `WIDTH` rows. A thread stands for a row, and `WIDTH`
    of them for the squares of their rows: each holds a column of every square, sums the products of that column with
    the pivot rows for all their rows, and trades the sums for those of its own row. A warp stops once its rows are
    done. Rows past the end repeat the last one in a panel, and are the identity's in the last leaf."""
    n, matrix, part = T.i64(a.shape[1]), T.i64(block.index().x), T.i64(0)
    if tail > 0:
        matrix, part = matrix % a.shape[0], matrix // a.shape[0]
    rank = T.i32(block.thread_rank())
    way = rank % WIDTH
    top = rank - way
    row = T.i64(top) if top < side else top + part * tail
    lines = [row + j if tail == 0 else min(row + j, n - 1) for j in range(WIDTH)]
    dual = inverse is not None
    last, steady = tail == 0 and not dual, dual or side <= warp.size()
    bound = T.i32(n + WIDTH - 1) // WIDTH * WIDTH if last else side
    held, rests = shared_array(a.dtype, (side + tail) * side), shared_array(a.dtype, side * WIDTH)
    diagonal = shared_array(a.dtype, side * WIDTH) if dual else rests
    zero, one = T.f32(0).to(a.dtype), T.f32(1).to(a.dtype)
    trip = min(4, side // WIDTH)
    for m in range(T.i64(0), bound, trip * WIDTH):
        if steady or (T.i64(warp.index()) + 1) * warp.size() > m:
            for t in [t for t in range(trip)]:
                k = m + way + t * WIDTH
                read = [a[matrix, min(line, n - 1), min(k, n - 1)] if last else a[matrix, line, k] for line in lines]
                for j in [j for j in range(WIDTH)]:
                    value = read[j]
                    if last:
                        value = math.where(lines[j] < n and k < n, value, math.where(k == lines[j], one, zero))
                    elif dual:
                        value = math.where(k <= lines[j], value, zero)
                    held[(rank + (T.i32(m) // WIDTH + t) * block.num_threads()) * WIDTH + j] = value
    failed = T.i32(0)
    block.sync()
    for i in range(T.i32(0), bound, WIDTH):
        works = steady or (T.i32(warp.index()) + 1) * warp.size() > i
        rest = [zero for _ in range(WIDTH)]
        if works:
            rest = [held[(top + q + i // WIDTH * block.num_threads()) * WIDTH + way] for q in range(WIDTH)]
            if i > 0:
                mine, pivot = _own(held, rank, i, T.i32(0), dual), _square(held, i + way, T.i32(0))
                sums = [-mine[j // WIDTH] * pivot[j % WIDTH] for j in range(WIDTH * WIDTH)]
                mine, pivot = _own(held, rank, i, T.i32(1), dual), _square(held, i + way, T.i32(1))
                for m in range(T.i32(2), i // WIDTH, 2):
                    later, pivots = _own(held, rank, i, m, dual), _square(held, i + way, m)
                    sums = _taken(sums, mine, pivot)
                    mine, pivot = _own(held, rank, i, m + 1, dual), _square(held, i + way, m + 1)
                    sums = _taken(sums, later, pivots)
                if i // WIDTH % 2 == 0:
                    sums = _taken(sums, mine, pivot)
                ours = _traded(_traded(_traded(sums, way, 4), way, 2), way, 1)
                rest = [ours[q] + rest[q] for q in range(WIDTH)]
            if top == i:
                for q in [q for q in range(WIDTH)]:
                    rests[rank * WIDTH + q] = rest[q]
        block.sync()
        if works:
            low = [rests[i * WIDTH + j] if j % WIDTH <= j // WIDTH else zero for j in range(WIDTH * WIDTH)]
            square, scale, line = zero, zero, rest
            for q in [q for q in range(WIDTH)]:
                here, root = low[q * WIDTH + q], math.rsqrt(low[q * WIDTH + q])
                low = [low[j] * root if j % WIDTH == q and j // WIDTH > q else low[j] for j in range(WIDTH * WIDTH)]
                low = [
                    math.fma(-low[j // WIDTH * WIDTH + q], low[j % WIDTH * WIDTH + q], low[j])
                    if j % WIDTH > q and j // WIDTH >= j % WIDTH
                    else low[j]
                    for j in range(WIDTH * WIDTH)
                ]
                square, scale = math.where(way == q, here, square), math.where(way == q, root, scale)
                value = rest[q] * root
                if dual:
                    line = [value if r == q else line[r] for r in range(WIDTH)]
                    rest = [math.where(rank == i + q, zero, rest[r]) for r in range(WIDTH)]
                    value = math.where(rank == i + q, root, value)
                rest = [
                    value if r == q else math.fma(-value, low[r * WIDTH + q], rest[r]) if r > q else rest[r]
                    for r in range(WIDTH)
                ]
            if failed == 0 and not low[WIDTH * WIDTH - 1] > 0:
                failed = i + 1
                for q in [WIDTH - 1 - q for q in range(WIDTH)]:
                    if not low[q * WIDTH + q] > 0:
                        failed = i + q + 1
            if top == i:
                near = square * scale
                near = math.fma(math.fma(-near, near, square), scale * 0.5, near)
                line = [math.where(way == q, near, line[q] if dual else rest[q]) for q in range(WIDTH)]
                if dual:
                    for q in [q for q in range(WIDTH)]:
                        diagonal[rank * WIDTH + q] = line[q]
                else:
                    rest = line
            for q in [q for q in range(WIDTH)]:
                held[(rank // WIDTH * WIDTH + q + i // WIDTH * block.num_threads()) * WIDTH + rank % WIDTH] = rest[q]
        block.sync()
    own = [diagonal[(top + j) * WIDTH + way] if dual else zero for j in range(WIDTH)]
    if part == 0 or top >= side:
        for m in range(T.i64(0), bound, WIDTH):
            read = _square(held, rank, T.i32(m) // WIDTH)
            if inverse is not None:
                for j in [j for j in range(WIDTH)]:
                    inverse[matrix, lines[j], m + way] = math.where(m >= top, read[j], zero)
                read = [math.where(m == top, own[j], read[j]) for j in range(WIDTH)]
            for j in [j for j in range(WIDTH)]:
                if not last or (lines[j] < n and m + way < n):
                    out[matrix, lines[j], m + way] = math.where(m + way <= lines[j], read[j], zero)
    if rank == side + tail - 1 and part == 0:
        _report(info, matrix, corner, failed, last)


@_factor.on(CPU)
def _factor_alone[E: T.fp](
    a: Tensor[E, T.L[3]],
    out: Tensor[E, T.L[3]],
    inverse: Tensor[E, T.L[3]] | None,
    info: Vector[T.i32],
    corner: T.i32,
    side=64,
    tail=0,
) -> None:
    """The factor and its inverse's transpose, element by element on the block's first thread, with no tail."""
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
        _report(info, matrix, corner, failed, inverse is None)


@kernel
def _invert[E: T.fp](lower: Tensor[E, T.L[3]], inverse: Tensor[E, T.L[3]], side=64) -> None:
    """The transpose of the inverse of one leaf of a triangular matrix a block, a row of it a thread. Each solves for
    its own row, `WIDTH` columns at a time, and `held` and `solved` are squares as `_factor` keeps them."""
    n = lower.shape[1]
    matrix, corner = block.index().x % lower.shape[0], block.index().x // lower.shape[0] * side
    rank = T.i32(block.thread_rank())
    line = T.i64(corner) + rank
    zero, one = T.f32(0).to(lower.dtype), T.f32(1).to(lower.dtype)
    held, solved = shared_array(lower.dtype, side * side), shared_array(lower.dtype, side * side)
    for m in range(T.i32(0), side // WIDTH):
        for q in [q for q in range(WIDTH)]:
            k = T.i64(corner) + m * WIDTH + q
            value = lower[matrix, line, k] if line < n and k <= line else one if k == line else zero
            held[(rank + m * block.num_threads()) * WIDTH + q] = value
    block.sync()
    for i in range(T.i32(0), side, WIDTH):
        rest = [one if rank == i + q else zero for q in range(WIDTH)]
        for m in range(rank // WIDTH, i // WIDTH):
            mine = [solved[(rank + m * block.num_threads()) * WIDTH + j] for j in range(WIDTH)]
            rows = [held[(i + j // WIDTH + m * block.num_threads()) * WIDTH + j % WIDTH] for j in range(WIDTH * WIDTH)]
            for j in [j for j in range(WIDTH)]:
                rest = [math.fma(-mine[j], rows[q * WIDTH + j], rest[q]) for q in range(WIDTH)]
        for q in [q for q in range(WIDTH)]:
            column = [held[(i + r + i // WIDTH * block.num_threads()) * WIDTH + q] for r in range(WIDTH)]
            value = rest[q] / column[q]
            rest = [math.fma(-value, column[r], rest[r]) if r > q else rest[r] for r in range(WIDTH)]
            rest = [value if r == q else rest[r] for r in range(WIDTH)]
        for q in [q for q in range(WIDTH)]:
            solved[(rank + i // WIDTH * block.num_threads()) * WIDTH + q] = rest[q]
            inverse[matrix, line, i + q] = rest[q]
    if held[(rank + rank // WIDTH * block.num_threads()) * WIDTH + rank % WIDTH] == 0:
        raise ValueError(f"matrix {matrix} is singular: its pivot {corner + rank + 1} is 0")
