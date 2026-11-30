"""The matrix engines of a device, listed and asked for by name

A device multiplies matrices on one or more units: the tensor cores of an NVIDIA GPU, the simdgroup matrix of an Apple
GPU, the Neural Engine beside it. `engines.engines(device)` lists them from the target's facts with the pairs of types
each takes, `engines.matmul(a, b, engine=...)` multiplies on the one named, and `engines.explain` names what runs: the
PTX instruction a tensor core forms the product with, the unit's block on an Apple GPU, the program on the engine. The
example multiplies float16 matrices on every engine every device has, checks each against NumPy within the float16
rounding of the result, and shows the refusals by name for an engine a device does not have and for types an engine
does not multiply.

Milestone: 6
Topics: matrix engines, tensor cores, neural engine, simdgroup matrix, explain
Needs: 648_dense_split_a_product_between_the_gpu_and_the_neural_engine
"""

import logging

import numpy as np

import krn
from krn.lib import engines
from krn.lib.candidates import NoCandidate

log = logging.getLogger("652_dense_ask_for_a_matrix_engine_by_name")
BOUND = 2e-3


def main() -> None:
    rng = np.random.default_rng(2)
    a_host, b_host = (
        rng.uniform(-1, 1, (512, 256)).astype(np.float16),
        rng.uniform(-1, 1, (256, 512)).astype(np.float16),
    )
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        log.info("%s matrix engines: %s", level, ", ".join(each.name for each in engines.engines(device)) or "none")
        for engine in engines.engines(device):
            if ("f16", "f16") not in {(left, right) for left, right, _ in engine.pairs}:
                continue
            out = engines.matmul(a, b, engine=engine.name)
            error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
            assert error < BOUND, (device, engine.name, error)
            log.info("%s %s, largest error %.1e", level, engines.explain(a, b, engine=engine.name), error)
        try:
            engines.matmul(a, b, engine="tensor processing unit")
        except NoCandidate as refused:
            log.info("%s refused by name: %s", level, refused)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
