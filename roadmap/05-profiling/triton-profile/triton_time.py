"""Steady time of the Triton tutorial product at tile shapes, measured as krn_time.py measures krn: the best mean of 5 batches.

python triton_time.py <dtype> <m> <bm,bn,bk,stages,warps> ...
"""

import sys
import time

import torch
import triton

from triton_launch_kernel import matmul_kernel

name, m = sys.argv[1], int(sys.argv[2])
dtype = getattr(torch, name)
a = (torch.rand(m, m, device="cuda") * 2 - 1).to(dtype)
b = (torch.rand(m, m, device="cuda") * 2 - 1).to(dtype)
c = torch.empty((m, m), device="cuda", dtype=torch.float32)


def steady(call, budget: float = 1.0) -> float:
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    start = time.perf_counter()
    call()
    torch.cuda.synchronize()
    calls = max(2, min(200, int(budget / 10 / max(time.perf_counter() - start, 1e-6))))
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            call()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - start) / calls)
    return best * 1e6


for schedule in sys.argv[3:]:
    bm, bn, bk, stages, warps = (int(x) for x in schedule.split(","))
    grid = (triton.cdiv(m, bm) * triton.cdiv(m, bn),)

    def call():
        matmul_kernel[grid](
            a, b, c, m, m, m, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, num_stages=stages, num_warps=warps,
        )  # fmt: skip

    us = steady(call)
    print(f"{name} {m} {schedule}: {us:8.1f} us  {2 * m**3 / us / 1e6:6.1f} TFLOPS")
