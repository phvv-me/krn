"""A negated half, a negated bfloat and a negated single on one card: the values and the instructions."""
import torch
import triton
import triton.language as tl


@triton.jit
def negate(out_ptr, x_ptr, N: tl.constexpr):
    lanes = tl.arange(0, N)
    x = tl.load(x_ptr + lanes)
    tl.store(out_ptr + lanes, -x)


print(triton.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
for dtype in (torch.float16, torch.bfloat16, torch.float32):
    x = torch.tensor([0.0, -0.0, 1.0, float("inf")] * 8, dtype=dtype, device="cuda")
    out = torch.empty_like(x)
    kernel = negate[(1,)](out, x, N=32, num_warps=1)
    body = [line.strip() for line in kernel.asm["ptx"].splitlines() if line.startswith("\t")]
    keep = [line for line in body if line.split()[0].split(".")[0] in ("neg", "sub", "xor", "cvt", "fma", "mul", "add")]
    print(dtype, out[:4].tolist(), keep[:6], flush=True)
