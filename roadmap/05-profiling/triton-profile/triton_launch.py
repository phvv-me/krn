"""The Triton tutorial product for Nsight Compute: python triton_launch.py <dtype> <m> <bm> <bn> <bk> <stages> <warps> [group_m]; the PTX and the
cubin are written to the folder in TRITON_OUT."""

import os
import sys

import torch
import triton

from triton_launch_kernel import matmul_kernel

name = sys.argv[1]
m, bm, bn, bk, stages, warps = (int(x) for x in sys.argv[2:8])
group = int(sys.argv[8]) if len(sys.argv) > 8 else 8
dtype = getattr(torch, name)
a = (torch.rand(m, m, device="cuda") * 2 - 1).to(dtype)
b = (torch.rand(m, m, device="cuda") * 2 - 1).to(dtype)
c = torch.empty((m, m), device="cuda", dtype=torch.float32)
grid = (triton.cdiv(m, bm) * triton.cdiv(m, bn),)
for _ in range(3):
    compiled = matmul_kernel[grid](
        a, b, c, m, m, m, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group, num_stages=stages, num_warps=warps,
    )  # fmt: skip
torch.cuda.synchronize()
out = os.environ.get("TRITON_OUT")
if out:
    os.makedirs(out, exist_ok=True)
    stem = f"{out}/triton-{name}-{m}-{bm}x{bn}x{bk}-s{stages}-w{warps}"
    open(f"{stem}.ptx", "w").write(compiled.asm["ptx"])
    open(f"{stem}.cubin", "wb").write(compiled.asm["cubin"])
    print("shared", compiled.metadata.shared, "regs", getattr(compiled, "n_regs", None))
