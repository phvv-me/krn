"""`Tensor.ein` on the host: an index-string expression run as views and the library ops that exist.

An identity permutes the input's axes and flattens its output groups as views. A reduction moves the kept axes to the
front in output order and folds the reduced axes into one, so `reduce` sees a matrix and reduces its last axis. A
matrix product passes the two inputs to `matmul`, transposed as views to (m, k) and (k, n). A flattened group that the
strides cannot express is copied first, and that copy is a PerformanceWarning naming its bytes.
"""

import operator
import warnings
from collections.abc import Callable, Mapping, Sequence
from math import prod
from typing import cast

from krn import Blocks, Tensor, block, kernel, pipelined, zeros
from krn import types as T
from krn._internals.layout.view import LayoutError
from krn.compiler.dtypes import from_sketch
from krn.errors import EinError, PerformanceWarning
from krn.frontend.ein import Elementwise, Expression, Group, Op, Reduction, is_elementwise, parse, solve
from krn.frontend.memory import Matrix
from krn.lib import lib
from krn.lib.tensor_copy import contiguous
from krn.lib.tensor_reduce import reduce
from krn.types.numbers.floating import fp

_COPY_RANK = 3  # the highest rank `contiguous` copies
_ELEMENTWISE: dict[Elementwise, Callable[[Tensor, Tensor], Tensor]] = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
}


TILE = 16  # the square tile of a batched product: one block per tile of each batch


@kernel
def _batched_matmul(a: Tensor[T.f32, T.L[3]], b: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    batch = block.index().z
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[2], 16):
        acc += a[batch, rows, ks] @ b[batch, ks, cols]
    out[batch, rows, cols] = acc


@kernel
def _batched_matmul_f16(a: Tensor[T.f16, T.L[3]], b: Tensor[T.f16, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    batch = block.index().z
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[2], 16):
        acc += a[batch, rows, ks] @ b[batch, ks, cols]
    out[batch, rows, cols] = acc


@kernel
def _batched_matmul_bf16(a: Tensor[T.bf16, T.L[3]], b: Tensor[T.bf16, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    batch = block.index().z
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[2], 16):
        acc += a[batch, rows, ks] @ b[batch, ks, cols]
    out[batch, rows, cols] = acc


def ein(source: Tensor, expr: str, others: Sequence[Tensor], op: Op | None) -> Tensor:
    expression = parse(expr)
    lengths = solve(expression, [tensor.shape for tensor in (source, *others)], op)
    if op is None and others and len(source.shape) == 3:
        return _batched(source, others[0])
    if op is not None and is_elementwise(op):
        return _elementwise(source, others[0], op, expression)
    if op is not None:
        return _reduce(source, op, expression, lengths)
    if others:
        return _matmul(source, others[0], expression)
    return _arrange(source, expression, lengths)


def _elementwise(a: Tensor, b: Tensor, op: Elementwise, expression: Expression) -> Tensor:
    """`op` of the two inputs, each permuted as a view to the output's axis order, so the host operator sees aligned
    axes. The operator checks the element types and the shapes, as it does for any two host tensors."""
    order = [name for group in expression.output for name in group]
    left, right = (
        tensor.transpose(*(operand.names.index(name) for name in order))
        for tensor, operand in zip((a, b), expression.operands, strict=True)
    )
    return _ELEMENTWISE[op](left, right)


def _arrange(source: Tensor, expression: Expression, lengths: Mapping[str, int]) -> Tensor:
    names = expression.operands[0].names
    order = [name for group in expression.output for name in group]
    return _flatten(source.transpose(*(names.index(name) for name in order)), _shape(expression.output, lengths))


def _reduce(source: Tensor, op: Reduction, expression: Expression, lengths: Mapping[str, int]) -> Tensor:
    operand = expression.operands[0]
    kept = [name for group in expression.output for name in group]
    axes = [operand.names.index(name) for name in (*kept, *operand.reduced)]
    folded = _flatten(
        source.transpose(*axes),
        (prod(lengths[name] for name in kept), prod(lengths[name] for name in operand.reduced)),
    )
    total = reduce(folded, op, axis=1, keepdims=False)
    return _flatten(total, _shape(expression.output, lengths))


@kernel
def _batched_matmul_f64(a: Tensor[T.f64, T.L[3]], b: Tensor[T.f64, T.L[3]], out: Tensor[T.f64, T.L[3]]) -> None:
    batch = block.index().z
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f64, 16, 16)
    for ks in pipelined(a.shape[2], 16):
        acc += a[batch, rows, ks] @ b[batch, ks, cols]
    out[batch, rows, cols] = acc


# each operand dtype's kernel and output type: float16 and bfloat16 accumulate in float32, float64 stays float64
BATCHED_KERNELS = {
    T.f32: (_batched_matmul, T.f32),
    T.f16: (_batched_matmul_f16, T.f32),
    T.bf16: (_batched_matmul_bf16, T.f32),
    T.f64: (_batched_matmul_f64, T.f64),
}


def _batched(a: Tensor, b: Tensor) -> Tensor:
    """`b m k, b k n -> b m n` as one launch of the batched kernel of the operands' dtype: block z is the batch, and
    blocks x and y are the tiles of each product. The launch names the batch axis, which the kernel reads, so the
    unused-axis check passes."""
    if a.dtype is not b.dtype:
        raise EinError(f"a batched product takes both operands in one dtype, got {a.dtype} and {b.dtype}: convert one")
    if a.dtype not in BATCHED_KERNELS:
        raise EinError(
            f"a batched product runs on float32, float16, bfloat16 and float64 operands, not {a.dtype}: convert them "
            "with `.to(T.f32)`"
        )
    kernel, out_dtype = BATCHED_KERNELS[a.dtype]
    batches, rows, _ = a.shape
    cols = b.shape[2]
    out = a.device._empty(out_dtype, *(batches, rows, cols))
    kernel[a.device](a, b, out, launch=Blocks(-(-cols // TILE), -(-rows // TILE), batches))
    return out


def _matmul(a: Tensor, b: Tensor, expression: Expression) -> Tensor:
    left, right = (operand.names for operand in expression.operands)
    contracted = next(name for name in left if name in right)
    rows = next(name for name in left if name != contracted)
    product = lib.matmul(
        _matrix(a if left[1] == contracted else a.transpose(1, 0)),
        _matrix(b if right[0] == contracted else b.transpose(1, 0)),
    )
    return product if expression.output[0] == (rows,) else product.transpose(1, 0)


def _matrix(tensor: Tensor) -> Matrix[fp]:
    """`tensor` as the matrix `matmul` takes: `solve` gives each operand of a product two axes, so the rank holds, and
    `matmul` refuses an element type it cannot multiply."""
    return cast(Matrix[fp], tensor)


def _shape(groups: Sequence[Group], lengths: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(prod(lengths[name] for name in group) for group in groups)


def _flatten(tensor: Tensor, shape: tuple[int, ...]) -> Tensor:
    """`tensor` in `shape` over the same elements: a view when its strides allow it, else a dense copy, which warns."""
    try:
        return tensor._reshape(shape)
    except LayoutError:
        if len(tensor.shape) > _COPY_RANK:
            raise EinError(
                f"ein cannot flatten a view of shape {tensor.shape} to {shape} without a copy, because its strides "
                f"cannot express the flattened axes, and it copies only ranks 1 to {_COPY_RANK}: flatten in two steps, "
                "first merging the axes adjacent in the input's stored order (such as `a b c d -> a b (c d)`), then "
                "flattening the groups from that lower-rank view"
            ) from None
        element = from_sketch(tensor.dtype)
        count = prod(tensor.shape)
        warnings.warn(
            f"ein copies {count} {element} elements ({count * element.bits // 8} bytes) to flatten {tensor.shape} to "
            f"{shape}, since the strides cannot express the flattened axes as a view",
            PerformanceWarning,
            stacklevel=5,
        )
        return contiguous(tensor)._reshape(shape)
