from types import SimpleNamespace

from krn import atomic, empty, empty_like, full, items, kernel, math, struct
from krn import types as T

memory = SimpleNamespace(empty=empty)


@struct
class Tiles:
    rows: int = 4
    cols: int = 8


@kernel
def product(a: T.mf32, b: T.mf32) -> T.mf32:
    out = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    for i, j in items(out):
        out[i, j] = sum(a[i, k] * b[k, j] for k in range(a.shape[-1]))
    return out


@kernel
def turned(x: T.mf32) -> T.mf32:
    rows, cols = x.shape
    out = empty((cols, rows), dtype=T.f32)
    for i, j in items(x):
        out[j, i] = x[i, j]
    return out


@kernel
def upper(x: T.mf32) -> T.mf32:
    out = empty_like(x)
    for i in items(x.shape[0]):
        for j in range(x.shape[1]):
            if i < j:
                out[i, j] = x[i, j]
            else:
                out[i, j] = 0.0
    return out


@kernel
def squares(x: T.mf32) -> T.mf32:
    return x**2


@kernel
def bounded(x: T.vf32, top: float) -> T.vf32:
    return math.where(x > 0, min(x, top), x.tanh(method="precise"))


@kernel
def doubled(x: T.mf32) -> T.mf32:
    x *= 2
    return x


@kernel
def centered(x: T.vf32) -> T.vf32:
    return x - x.mean()


@kernel
def centered_rows(x: T.mf32) -> T.mf32:
    x -= x.mean(1, keepdims=True)
    return x


@kernel
def column_ranges(x: T.mf32) -> tuple[T.vf32, T.vi32]:
    return x.max(0) - x.min(0), x.argmax(0)


@kernel
def row_products(x: T.mf32, y: T.mf32) -> T.vf32:
    return (x * y).sum(1)


@kernel
def row_softmax(x: T.mf32) -> T.mf32:
    raised = (x - x.max(1, keepdims=True)).exp()
    return raised / raised.sum(1, keepdims=True)


@kernel
def signs(x: T.mf32, y: T.mf32) -> T.mf32:
    return math.where(x.T > 0, x.T, y[:, ::-1])


@kernel
def raised(x: T.mf32, y: T.vf32) -> T.mf32:
    x += y.exp()
    return x


@kernel
def halves(x: T.vf32) -> tuple[T.vf32, T.vf32]:
    lo = empty_like(x)
    hi = empty_like(x)
    for i in items(x):
        lo[i] = x[i]
        hi[i] = x[i] + 1
    return lo, hi


@kernel
def total(x: T.vu32) -> T.vu32:
    acc = full(1, 0, dtype=T.u32)
    for i in items(x):
        atomic.add(acc, 0, x[i])
    return acc
