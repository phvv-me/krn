"""Checks cuDNN's convolution over runs of images against the same call in one run and against krn's own kernel.

Lowers `cudnn.MOST_ELEMENTS` to three images of each case, so a batch splits into runs of three with a shorter last
one, and logs for each case and type the largest difference of the runs from one run and from krn's own kernel, as a
share of the largest value. Exits 1 when a difference passes the type's bound.

argv: the images of each case. Run on an NVIDIA device, in a tree with `cudnn-runs.diff`."""

import logging
import sys
from itertools import product
from math import prod

import numpy as np

import krn
from krn import T
from krn.facts.targets import NV
from krn.lang.nv import cudnn
from krn.lib.convolution.call import Call
from krn.lib.convolution.conv import Conv

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger("cudnn_runs")

BOUNDS = {T.f32: 1e-4, T.f16: 2e-2}
CASES: dict[str, tuple[tuple[int, ...], tuple[int, ...], Conv]] = {
    "transposed 3-D, strided, padded and dilated": (
        (8, 4, 6, 6),
        (8, 6, 3, 3, 3),
        Conv(stride=2, padding=1, dilation=2, transposed=True),
    ),
    "transposed 3-D, grouped": ((8, 5, 6, 7), (8, 2, 3, 3, 3), Conv(stride=2, padding=1, groups=4, transposed=True)),
    "1-D, dilated and strided": ((16, 4000), (32, 16, 3), Conv(stride=3, dilation=4)),
    "2-D, padded": ((8, 24, 24), (16, 8, 3, 3), Conv(padding=1)),
}


def convolved[E: T.fp](call: Call[E], most: int) -> np.ndarray:
    """cuDNN's result of `call` with at most `most` elements a descriptor."""
    out = krn.empty(call.problem.out[:2] + call.sizes[3 - call.rank :], dtype=call.x.dtype, device=call.x.device)
    kept, cudnn.MOST_ELEMENTS = cudnn.MOST_ELEMENTS, most
    try:
        cudnn.convolve(call.x, call.w, out, call.problem, call.x.device.launch_stream())
    finally:
        cudnn.MOST_ELEMENTS = kept
    return out.numpy().astype(np.float64)


def differs[E: T.fp](name: str, call: Call[E]) -> bool:
    """Log the case's differences and return whether one passes the type's bound."""
    own = krn.empty(call.problem.out[:2] + call.sizes[3 - call.rank :], dtype=call.x.dtype, device=call.x.device)
    call.own(own)
    reference = own.numpy().astype(np.float64)
    image = max(prod(call.problem.x[1:]), prod(call.problem.out[1:]))
    whole, runs = convolved(call, cudnn.MOST_ELEMENTS), convolved(call, 3 * image)
    scale = float(np.abs(reference).max())
    from_whole, from_own = (float(np.abs(runs - other).max()) / scale for other in (whole, reference))
    report = "%s, %s, %d images in runs of 3: %.2e from one run, %.2e from krn's own"
    log.info(report, name, T.name_of(call.x.dtype), call.x.shape[0], from_whole, from_own)
    return max(from_whole, from_own) > BOUNDS[call.x.dtype]


def main() -> None:
    images = int(sys.argv[1])
    device = next(each for each in krn.devices() if isinstance(each.target, NV))
    rng = np.random.default_rng(20261208)
    failed = False
    with device:
        for (name, (x_shape, w_shape, conv)), host in product(CASES.items(), (np.float32, np.float16)):
            x = krn.tensor(rng.uniform(-1, 1, (images, *x_shape)).astype(host))
            w = krn.tensor(rng.uniform(-1, 1, w_shape).astype(host))
            failed |= differs(name, Call(conv=conv, x=x, w=w))
    raise SystemExit(int(failed))


main()
