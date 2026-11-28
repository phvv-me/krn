"""KernelBench level 1, the convolutions: cross-correlation and its transpose over any number of spatial axes, with
stride, padding, dilation and groups, in float64: one einsum over the channels for each kernel tap of each group."""

import itertools

import numpy as np

EVERY = (slice(None), slice(None))
type Axes = int | list[int]


def reference(
    x: np.ndarray,
    w: np.ndarray,
    transposed: bool = False,
    stride: Axes = 1,
    padding: Axes = 0,
    dilation: Axes = 1,
    groups: int = 1,
    output_padding: Axes = 0,
    depthwise: bool = False,
) -> np.ndarray:
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    groups = v.shape[1] if depthwise else groups
    strides, pads, steps, extras = (
        item if isinstance(item, list) else [item] * (v.ndim - 2)
        for item in (stride, padding, dilation, output_padding)
    )
    parts = zip(np.split(v, groups, axis=1), np.split(kernel, groups, axis=0), strict=True)
    if transposed:
        return np.concatenate([_transposed(part, taps, strides, pads, steps, extras) for part, taps in parts], axis=1)
    return np.concatenate([_forward(part, taps, strides, pads, steps) for part, taps in parts], axis=1)


def _forward(v: np.ndarray, kernel: np.ndarray, strides: list[int], pads: list[int], steps: list[int]) -> np.ndarray:
    sizes, taps = v.shape[2:], kernel.shape[2:]
    padded = np.pad(v, ((0, 0), (0, 0), *((pad, pad) for pad in pads)))
    extents = [
        (size + 2 * pad - step * (k - 1) - 1) // stride + 1
        for size, pad, step, k, stride in zip(sizes, pads, steps, taps, strides, strict=True)
    ]
    out = np.zeros((v.shape[0], kernel.shape[0], *extents))
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * step, t * step + (extent - 1) * stride + 1, stride)
            for t, step, extent, stride in zip(tap, steps, extents, strides, strict=True)
        )
        out += np.einsum("ni...,oi->no...", padded[(*EVERY, *window)], kernel[(*EVERY, *tap)], optimize=True)
    return out


def _transposed(
    v: np.ndarray, kernel: np.ndarray, strides: list[int], pads: list[int], steps: list[int], extras: list[int]
) -> np.ndarray:
    sizes, taps = v.shape[2:], kernel.shape[2:]
    spans = [
        (size - 1) * stride + step * (k - 1) + 1 + extra
        for size, stride, step, k, extra in zip(sizes, strides, steps, taps, extras, strict=True)
    ]
    canvas = np.zeros((v.shape[0], kernel.shape[1], *spans))
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * step, t * step + (size - 1) * stride + 1, stride)
            for t, step, size, stride in zip(tap, steps, sizes, strides, strict=True)
        )
        canvas[(*EVERY, *window)] += np.einsum("ni...,io->no...", v, kernel[(*EVERY, *tap)], optimize=True)
    return canvas[(*EVERY, *(slice(pad, span - pad) for pad, span in zip(pads, spans, strict=True)))]
