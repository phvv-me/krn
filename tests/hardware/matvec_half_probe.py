"""Which body krn's plan_matmul picks for L1_004's matrix-vector product on this GPU, by type and depth, and its error
against float64 on the same rounded inputs: the largest absolute error and the largest in units of kbench's tolerance
(atol 1e-4 plus rtol times the expected value). Board 9 found the half types outside it at 10,000 on the GH200."""

import logging

import numpy as np

import krn
from krn import T, lib
from krn.lib.lib import dispatcher

TYPES = {"float32": (T.f32, 1e-3), "float16": (T.f16, 1e-3), "bfloat16": (T.bf16, 0.0078125)}

logging.basicConfig(level=logging.DEBUG, format="%(name)s: %(message)s")
for noisy in ("numba", "urllib3", "filelock", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
for depth in (1000, 10000, 100000):
    left, right = rng.uniform(-1, 1, (4096, depth)), rng.uniform(-1, 1, (depth, 1))
    for name, (dtype, rtol) in TYPES.items():
        a, x = (krn.tensor(v, dtype=dtype, device=device) for v in (left, right))
        plan = lib.plan_matmul(a, x, out=krn.empty((4096, 1), dtype=T.f32, device=device))
        wide = a.numpy().astype(np.float64) @ x.numpy().astype(np.float64)
        error = np.abs(plan().numpy() - wide)
        logging.info(
            "RESULT k=%d %s: body %s, max abs error %.2e, worst %.2f tolerances",
            depth,
            name,
            plan.algorithm,
            error.max(),
            (error / (1e-4 + rtol * np.abs(wide))).max(),
        )
chooser = dispatcher(device.target)
for (_, problem), choice in chooser.choices.items():
    logging.info(
        "CHOICE %s %s: pool %s, eligible %s, stored winner %s",
        problem.shape,
        [getattr(t, "__name__", t) for t in problem.dtypes],
        [c.name for c in choice.pool],
        [c.name for c in choice.eligible],
        chooser.tuning.winners.get(choice.key),
    )
