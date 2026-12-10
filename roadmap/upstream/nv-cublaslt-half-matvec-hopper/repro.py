"""The error of a float16 matrix-vector product in cuBLASLt, with a float32 compute and result type, by each
algorithm its heuristic offers: all algorithms, those without tensor cores, those with tensor cores only, and the same
values as float32 inputs. Each line is the largest absolute error against float64 on the same inputs, and the mean
error toward zero (positive where the results are pulled toward zero). nvmath-python and NumPy only; run on an NVIDIA
GPU: `python repro.py`."""

import logging
from importlib.metadata import version

import numpy as np
from nvmath import CudaDataType
from nvmath.bindings import cublasLt
from nvmath.linalg.advanced import Matmul, MatmulComputeType
from nvmath.linalg.advanced import MatmulNumericalImplFlags as Flags

ROWS = 4096
OPTIONS = {"compute_type": MatmulComputeType.COMPUTE_32F, "result_type": CudaDataType.CUDA_R_32F}
MASKS = {
    "any": Flags.ALL,
    "no tensor cores": Flags.ALL & ~Flags.OP_TYPE_TENSOR_MASK,
    "tensor cores only": Flags.ALL & ~Flags.OP_TYPE_FMA,
}

logging.basicConfig(level=logging.WARNING, format="%(message)s")  # nvmath logs its phases on the root logger
log = logging.getLogger("repro")
log.setLevel(logging.INFO)
log.info("nvmath-python %s, cuBLASLt %s", version("nvmath-python"), cublasLt.get_version())
for depth in (10_000, 100_000):
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (ROWS, depth)).astype(np.float16)
    x = rng.uniform(-1, 1, (depth, 1)).astype(np.float16)
    exact = (a.astype(np.float64) @ x.astype(np.float64)).ravel()
    for dtype in (np.float16, np.float32):
        for name, mask in MASKS.items():
            with Matmul(a.astype(dtype), x.astype(dtype), options=OPTIONS) as product:
                try:
                    algorithms = product.plan(preferences={"limit": 4, "numerical_impl_mask": mask})
                except (RuntimeError, cublasLt.cuBLASLtError) as error:
                    log.info("k=%d %s, %s: no algorithm (%s)", depth, np.dtype(dtype), name, error)
                    continue
                for algorithm in algorithms:
                    error = product.execute(algorithm=algorithm).astype(np.float64).ravel() - exact
                    log.info(
                        "k=%d %s, %s: algorithm %d tile %s stages %s split_k %d cluster %s: "
                        "max |error| %.2e, mean error toward zero %+.2e",
                        depth,
                        np.dtype(dtype),
                        name,
                        algorithm.algorithm_id,
                        algorithm.tile,
                        algorithm.stages,
                        algorithm.split_k,
                        algorithm.cluster_shape,
                        np.abs(error).max(),
                        -np.mean(np.sign(exact) * error),
                    )
