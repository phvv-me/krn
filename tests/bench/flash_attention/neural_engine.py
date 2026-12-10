import mmap
from collections.abc import Callable
from math import ceil, floor, log2, sqrt

import mlx.core as mx
import numpy as np

import krn
from krn import T, Tensor
from krn.lang.apple import npu
from krn.lib.candidates import Declined


def _split(tensor: np.ndarray, bound: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale each head by a power of two so the leading integer dot is exact in FP16."""
    batch, heads, length, width = tensor.shape
    values = tensor.reshape(batch * heads, length, width).astype(np.float32)
    peak = np.max(np.abs(values), axis=(1, 2), keepdims=True)
    unit = np.exp2(np.ceil(np.log2(np.where(peak == 0, 1, peak)))) / bound
    values /= unit
    return values, np.rint(values), unit


def _residual(query: np.ndarray, qhigh: np.ndarray, key: np.ndarray, khigh: np.ndarray) -> mx.array:
    """The two FP32 terms left after the Neural Engine computes the exact integer product."""
    q, qh, k, kh = (mx.from_dlpack(x, copy=False) for x in (query, qhigh, key, khigh))
    return (q - qh) @ k.swapaxes(-1, -2) + qh @ (k - kh).swapaxes(-1, -2)


def prepare(q: Tensor, k: Tensor, v: Tensor, *, npu_rows: int | None) -> Callable[[], mx.array]:
    """Split FP16 attention products between the M4 GPU and Neural Engine.

    In prefill the NPU takes the leading rows of Q; the GPU runs fused SDPA on the other queries.
    For one query the NPU takes the leading rows of K; the GPU scores the remaining keys and
    normalizes the joined logits over every key. Pass None explicitly for the historical all-NPU score control.
    Each call reads the current inputs and includes packing, submission, reassembly and synchronization.
    """
    device = q.device
    if device.target.arch != "apple_m4" or k.device != device or v.device != device:
        raise Declined("the attention experiment requires M4 GPU tensors sharing the Neural Engine")
    if any(x.dtype != T.f16 for x in (q, k, v)):
        raise Declined("the attention experiment requires native FP16 Q, K and V")
    if any(len(x.shape) != 4 for x in (q, k, v)):
        raise Declined("the attention experiment requires batch, head, sequence and feature dimensions")
    batch, heads, queries, width = q.shape
    keys = k.shape[2]
    if k.shape != (batch, heads, keys, width) or k.shape[:3] != v.shape[:3] or width % npu.LANE:
        raise Declined("the Neural Engine score product requires matching heads and a width in whole 32-element lanes")
    if min(batch, heads, queries, keys, width, v.shape[3]) < 1:
        raise Declined("the Neural Engine score product requires nonempty inputs")
    if npu_rows is not None and not 0 < npu_rows < (keys if queries == 1 else queries):
        raise Declined("a split requires at least one score row on each engine")
    ane_queries = npu_rows if npu_rows is not None and queries > 1 else queries
    ane_keys = npu_rows if npu_rows is not None and queries == 1 else keys
    # Each small input needs its own whole page even for a single query. The score output needs one too.
    minimum = max(ceil(mmap.PAGESIZE / (2 * width)), ceil((mmap.PAGESIZE / 2) ** 0.5))
    rows, cols = (ceil(max(n, minimum) / npu.LANE) * npu.LANE for n in (ane_queries, ane_keys))
    groups = batch * heads
    if width > 2048:
        raise Declined("the exact leading FP16 dot supports at most 2048 features per head")
    products = 3 if npu_rows is None else 1
    if max(products * groups, rows, cols) > npu.EXTENT:
        raise Declined("the score product exceeds the Neural Engine matrix extent")
    bound = 2 ** floor(log2(sqrt(2048 / width)))
    a, bt, scores = (
        krn.empty((products, groups, m, n), dtype=T.f16, device=device)
        for m, n in ((rows, width), (width, cols), (rows, cols))
    )
    mil = npu.matmul_mil(rows, width, cols, batches=products * groups)
    product = npu.program(("attention-scores", mil), mil)
    ports = product.bind({"a": npu.surface_of(a), "b": npu.surface_of(bt)}, {"c": npu.surface_of(scores)})
    left, right = np.asarray(a), np.asarray(bt)
    left.fill(0)
    right.fill(0)
    gpu_q, gpu_k, value = (mx.from_dlpack(t, copy=False) for t in (q, k, v))

    def run() -> mx.array:
        q_host, k_host = np.asarray(q), np.asarray(k)
        np.asarray(v)  # Wait for the current KRN producer of the shared value buffer.
        query, qhigh, qunit = _split(q_host[:, :, :ane_queries], bound)
        key, khigh, kunit = _split(k_host[:, :, :ane_keys], bound)
        # QK = Qhi Khi + (Q - Qhi) K + Qhi (K - Khi). Only the two small terms round.
        left[0, :, :ane_queries] = qhigh
        right[0, :, :, :ane_keys] = khigh.swapaxes(1, 2)
        if products == 3:
            left[2, :, :ane_queries] = qhigh
            left[1, :, :ane_queries] = query - qhigh
            right[1, :, :, :ane_keys] = key.swapaxes(1, 2)
            right[2, :, :, :ane_keys] = (key - khigh).swapaxes(1, 2)
        with mx.stream(mx.gpu):
            other = None
            residual = None
            if ane_queries < queries:
                other = mx.fast.scaled_dot_product_attention(gpu_q[:, :, ane_queries:], gpu_k, value, scale=width**-0.5)
            elif ane_keys < keys:
                gpu_key = gpu_k[:, :, ane_keys:].astype(mx.float32)
                other = (gpu_q.astype(mx.float32) @ gpu_key.swapaxes(-1, -2)) * (width**-0.5)
            if other is not None:
                residual = _residual(query, qhigh, key, khigh)
                mx.async_eval(other, residual)
            product.evaluate(*ports)
            terms = mx.from_dlpack(scores, copy=False)[:, :, :ane_queries, :ane_keys].astype(mx.float32)
            total = mx.sum(terms, axis=0) if residual is None else terms[0] + residual
            logits = total * mx.array(qunit * kunit * (width**-0.5))
            logits = logits.reshape(batch, heads, ane_queries, ane_keys)
            if other is not None and ane_keys < keys:
                logits = mx.concatenate([logits, other], axis=-1)
            weights = mx.softmax(logits, axis=-1, precise=True)
            result = (weights @ value.astype(mx.float32)).astype(mx.float16)
            if other is not None and ane_queries < queries:
                result = mx.concatenate([result, other], axis=2)
            mx.eval(result)
            return result

    return run
