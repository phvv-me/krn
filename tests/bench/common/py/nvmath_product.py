import torch
from nvmath.linalg.advanced import Matmul, MatmulComputeType, MatmulOptions

OPTIONS = MatmulOptions(compute_type=MatmulComputeType.COMPUTE_32F, inplace=True)


def planned(left: torch.Tensor, right: torch.Tensor, dtype: torch.dtype) -> Matmul:
    """Plan a cuBLASLt product with FP32 accumulation and the case's declared output dtype."""
    out = torch.empty((*left.shape[:-1], right.shape[-1]), device=left.device, dtype=dtype)
    product = Matmul(left, right, out, beta=0.0, options=OPTIONS)
    product.plan()
    return product
