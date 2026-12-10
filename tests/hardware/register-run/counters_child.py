"""The launches `counters_probe.py` measures, one call each in float32: krn's softmax at 10,000 by 10,000 and 1,000 by
1,000, layer norm over the three trailing axes of 100⁴, and a row cumsum at 10,000 by 10,000."""

from functools import partial

import numpy as np

import krn
from krn import T, kernel, math
from krn.la import normalize, softmax


@kernel
def cumsum_rows[E: T.fp, D: T.fp, A: T.fp](x: krn.Matrix[E], out: krn.Matrix[D], acc: type[A]) -> None:
    out[:, :] = x[:, :].to(acc).cumsum(1)


device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(3)
wide = krn.tensor(rng.standard_normal((10000, 10000)).astype(np.float32), device=device)
small = krn.tensor(rng.standard_normal((1000, 1000)).astype(np.float32), device=device)
cube = krn.tensor(rng.random((100, 100, 100, 100)).astype(np.float32), device=device)
total = krn.empty((10000, 10000), dtype=T.f32, device=device)
softmax(wide).numpy()
softmax(small).numpy()
normalize(cube, 3, center=math.mean, scale=partial(math.rms, eps=1e-5)).numpy()
cumsum_rows(wide, total, acc=T.f32)
total.numpy()
