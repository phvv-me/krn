from krn import Matrix, Tensor, Vector, atomic, items, kernel
from krn import types as T


@kernel
def pairs(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for b, c in items(x):
        out[b, c] = x[b, c] * 2.0


@kernel
def transpose_last_two(x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    for a, b, c in items(x):
        out[a, c, b] = x[a, b, c]


@kernel
def mismatched(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for b, c in items(x.shape[0]):
        out[b, c] = x[b, c]


@kernel
def assigns_the_pair(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for b, c in items(x):
        b = c
        out[b, c] = x[b, c]


@kernel
def rank_four_doubled(x: Tensor[T.f32, T.L[4]], out: Tensor[T.f32, T.L[4]]) -> None:
    for a, b, c, d in items(x):
        out[a, b, c, d] = x[a, b, c, d] * 2.0


@kernel
def guarded_output(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        if out.shape[0] <= i:
            pass
        else:
            out[i] = x[i]


@kernel
def guard_only_one_input(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        if i < x.shape[0]:
            out[i] = x[i]
        else:
            out[i] = y[i]


@kernel
def inclusive_bound(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        if i <= x.shape[0]:
            out[i] = x[i]


@kernel
def read_after_guard(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        if i < x.shape[0]:
            out[i] = x[i]
        out[i] = x[i] + 1.0


@kernel
def padded_matrix(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for row, col in items(out):
        if row < x.shape[0] and col < x.shape[1]:
            out[row, col] = x[row, col]
        else:
            out[row, col] = 0.0


@kernel
def guard_only_rows(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for row, col in items(out):
        if row < x.shape[0]:
            out[row, col] = x[row, col]


@kernel
def count_changes(values: Vector[T.i32], counts: Vector[T.i32]) -> None:
    for i in items(values):
        atomic.add(counts, i, values[i])


@kernel
def bounded_changes(values: Vector[T.i32], counts: Vector[T.i32]) -> None:
    for i in items(values):
        if i < counts.shape[0]:
            atomic.add(counts, i, values[i])


@kernel
def write_if_multiple_rows(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for row, col in items(x):
        if x.shape[0] > 1:
            out[row, col] = x[row, col]
