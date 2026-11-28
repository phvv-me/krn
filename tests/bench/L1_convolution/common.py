"""KernelBench level 1, the convolutions: cross-correlation and its transpose over any number of spatial axes, in
float64, one einsum over the channels for each kernel tap."""

import itertools

import numpy as np

EVERY = (slice(None), slice(None))


def reference(
    x: np.ndarray, w: np.ndarray, transposed: bool = False, padding: int | list[int] = 0, dilation: int | list[int] = 1
) -> np.ndarray:
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    sizes, taps = v.shape[2:], kernel.shape[2:]
    pads, steps = (item if isinstance(item, list) else [item] * len(sizes) for item in (padding, dilation))
    positions = list(itertools.product(*(range(k) for k in taps)))
    if transposed:
        spans = [size + step * (k - 1) for size, step, k in zip(sizes, steps, taps, strict=True)]
        canvas = np.zeros((v.shape[0], kernel.shape[1], *spans))
        for tap in positions:
            window = tuple(slice(t * step, t * step + size) for t, step, size in zip(tap, steps, sizes, strict=True))
            canvas[(*EVERY, *window)] += np.einsum("ni...,io->no...", v, kernel[(*EVERY, *tap)], optimize=True)
        return canvas[(*EVERY, *(slice(pad, span - pad) for pad, span in zip(pads, spans, strict=True)))]
    padded = np.pad(v, ((0, 0), (0, 0), *((pad, pad) for pad in pads)))
    extents = [size + 2 * pad - step * (k - 1) for size, pad, step, k in zip(sizes, pads, steps, taps, strict=True)]
    out = np.zeros((v.shape[0], kernel.shape[0], *extents))
    for tap in positions:
        window = tuple(slice(t * step, t * step + extent) for t, step, extent in zip(tap, steps, extents, strict=True))
        out += np.einsum("ni...,oi->no...", padded[(*EVERY, *window)], kernel[(*EVERY, *tap)], optimize=True)
    return out
