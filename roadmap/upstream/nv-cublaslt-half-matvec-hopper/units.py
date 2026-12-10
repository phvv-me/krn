"""Whether a half matrix-vector product loses speed when cuBLASLt keeps to FMA algorithms, the speed side of
`repro.py`. For each shape and half type, the heuristic's first four algorithms with any unit and with no tensor
cores: each one's id, split, largest error against float64, and mean time of a call on device operands, which at
K = 2**20 is all device time. PyTorch and nvmath-python only; run on an NVIDIA GPU: `python units.py`."""

import logging

import torch
from nvmath import CudaDataType
from nvmath.linalg.advanced import Matmul, MatmulComputeType
from nvmath.linalg.advanced import MatmulNumericalImplFlags as Flags

SHAPES = ((4096, 10_000), (4096, 100_000), (2048, 1 << 20))  # rows and depth; the last is L1_004's kb size
CANDIDATES, CALLS = 4, 20
OPTIONS = {"compute_type": MatmulComputeType.COMPUTE_32F, "result_type": CudaDataType.CUDA_R_32F}
MASKS = {"any": Flags.ALL, "no tensor cores": Flags.ALL & ~Flags.OP_TYPE_TENSOR_MASK}

logging.basicConfig(level=logging.WARNING, format="%(message)s")  # nvmath logs its phases on the root logger
log = logging.getLogger("units")
log.setLevel(logging.INFO)
log.info("%s, torch %s", torch.cuda.get_device_name(), torch.__version__)
torch.manual_seed(0)
for rows, depth in SHAPES:
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.empty(rows, depth, dtype=dtype, device="cuda").uniform_(-1, 1)
        x = torch.empty(depth, 1, dtype=dtype, device="cuda").uniform_(-1, 1)
        exact = a.double() @ x.double()
        for name, mask in MASKS.items():
            with Matmul(a, x, options=OPTIONS) as product:
                for rank, algorithm in enumerate(
                    product.plan(preferences={"limit": CANDIDATES, "numerical_impl_mask": mask})
                ):
                    error = (product.execute(algorithm=algorithm).double() - exact).abs().max().item()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(CALLS):
                        product.execute(algorithm=algorithm)
                    end.record()
                    end.synchronize()
                    seconds = start.elapsed_time(end) / CALLS / 1e3
                    log.info(
                        "UNITS %dx%d %s, %s #%d: algorithm %d split %d, max |error| %.2e, %.1f us a call, %.2f TB/s",
                        rows,
                        depth,
                        dtype,
                        name,
                        rank,
                        algorithm.algorithm_id,
                        algorithm.split_k,
                        error,
                        1e6 * seconds,
                        a.nbytes / seconds / 1e12,
                    )
        del a, x, exact
