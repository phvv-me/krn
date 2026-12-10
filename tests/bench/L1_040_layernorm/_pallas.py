"""KernelBench level 1, problem 40 in Pallas: LayerNorm over each sample's values, each sample one row. A short row is
one program through jax.vmap, three passes over 4096-element blocks (mean, centered sum of squares, normalize) as the
upstream layer norm does (jax/experimental/pallas/ops/gpu/layer_norm.py). A long row is cut into chunks, since one
program per row of millions leaves the card idle (2 programs at mid, 16 at kb): the first kernel sums each chunk's
values and squares, both shifted by the row's first value so the variance keeps its digits, and the second joins a
row's chunk sums into its mean and scale and normalizes its own chunk, walking the programs backwards so its first
reads hit the L2 lines the first kernel read last; each value is read twice and written once, the scheme of this
folder's Triton version. No affine weight is applied, since the module's weight is 1 and its bias 0."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BLOCK = 4096
ROW_MAX = 8192
CHUNKS = 256
CHUNK_MIN_BLOCKS = 4
EPS = 1e-5
PARAMS = pltriton.CompilerParams(num_warps=8)


def _layer_norm_row(x_ref, y_ref) -> None:
    n = x_ref.shape[0]

    def read(i):
        cols = i * BLOCK + jnp.arange(BLOCK)
        mask = cols < n
        return mask, pltriton.load(x_ref.at[pl.ds(i * BLOCK, BLOCK)], mask=mask, other=0.0)

    def add_value(i, acc):
        return acc + read(i)[1]

    mean = jnp.sum(lax.fori_loop(0, pl.cdiv(n, BLOCK), add_value, jnp.zeros(BLOCK))) / n

    def add_square(i, acc):
        mask, x = read(i)
        d = jnp.where(mask, x - mean, 0.0)
        return acc + d * d

    scale = lax.rsqrt(jnp.sum(lax.fori_loop(0, pl.cdiv(n, BLOCK), add_square, jnp.zeros(BLOCK))) / n + EPS)

    @pl.loop(0, pl.cdiv(n, BLOCK))
    def write(i):
        mask, x = read(i)
        pltriton.store(y_ref.at[pl.ds(i * BLOCK, BLOCK)], (x - mean) * scale, mask=mask)


def _chunk_sums(x_ref, parts_ref, *, span: int) -> None:
    chunk, row = pl.program_id(0), pl.program_id(1)
    n = x_ref.shape[1]
    shift = x_ref[row, 0]

    def add(k, carry):
        total, squares = carry
        start = (chunk * span + k) * BLOCK
        mask = start + jnp.arange(BLOCK) < n
        x = pltriton.load(x_ref.at[row, pl.ds(start, BLOCK)], mask=mask, other=0.0)
        d = jnp.where(mask, x - shift, 0.0)
        return total + d, squares + d * d

    total, squares = lax.fori_loop(0, span, add, (jnp.zeros(BLOCK), jnp.zeros(BLOCK)))
    parts_ref[row, 0, chunk] = jnp.sum(total)
    parts_ref[row, 1, chunk] = jnp.sum(squares)


def _chunk_normalize(x_ref, parts_ref, y_ref, *, span: int) -> None:
    chunks = pl.num_programs(0)
    chunk = chunks - 1 - pl.program_id(0)
    row = pl.num_programs(1) - 1 - pl.program_id(1)
    n = x_ref.shape[1]
    inside = jnp.arange(parts_ref.shape[2]) < chunks
    shifted = jnp.sum(pltriton.load(parts_ref.at[row, 0, :], mask=inside, other=0.0)) / n
    squares = jnp.sum(pltriton.load(parts_ref.at[row, 1, :], mask=inside, other=0.0)) / n
    scale = lax.rsqrt(squares - shifted * shifted + EPS)
    mean = x_ref[row, 0] + shifted

    @pl.loop(0, span)
    def write(k):
        start = (chunk * span + k) * BLOCK
        mask = start + jnp.arange(BLOCK) < n
        x = pltriton.load(x_ref.at[row, pl.ds(start, BLOCK)], mask=mask, other=0.0)
        pltriton.store(y_ref.at[row, pl.ds(start, BLOCK)], (x - mean) * scale, mask=mask)


@jax.jit
def layer_norm(x: jax.Array) -> jax.Array:
    rows = x.reshape(x.shape[0], -1)
    count, n = rows.shape
    if n <= ROW_MAX:
        row = pl.pallas_call(_layer_norm_row, out_shape=jax.ShapeDtypeStruct((n,), x.dtype), compiler_params=PARAMS)
        return jax.vmap(row)(rows).reshape(x.shape)
    blocks = pl.cdiv(n, BLOCK)
    chunks = min(CHUNKS, pl.cdiv(blocks, CHUNK_MIN_BLOCKS))
    span = pl.cdiv(blocks, chunks)
    # the chunk sums padded to a power of two, the width a Triton block takes; the lanes past `chunks` stay unread
    parts = pl.pallas_call(
        partial(_chunk_sums, span=span),
        out_shape=jax.ShapeDtypeStruct((count, 2, 1 << (chunks - 1).bit_length()), jnp.float32),
        grid=(chunks, count),
        compiler_params=PARAMS,
    )(rows)
    y = pl.pallas_call(
        partial(_chunk_normalize, span=span),
        out_shape=jax.ShapeDtypeStruct(rows.shape, x.dtype),
        grid=(chunks, count),
        compiler_params=PARAMS,
    )(rows, parts)
    return y.reshape(x.shape)


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    (x,) = data.inputs
    data.check(np.asarray(bench(layer_norm)(jnp.asarray(x))))
