"""torch._scaled_mm of two float8_e4m3fn matrices, the leaderboard's torch row, for Nsight Compute: python torch_launch.py <m>."""

import sys

import torch

m = int(sys.argv[1])
a = (torch.rand(m, m, device="cuda") * 2 - 1).to(torch.float8_e4m3fn)
b = (torch.rand(m, m, device="cuda") * 2 - 1).to(torch.float8_e4m3fn)
unit = torch.ones((), device="cuda")
for _ in range(3):
    torch._scaled_mm(a, b.t().contiguous().t(), unit, unit, out_dtype=torch.float32)
torch.cuda.synchronize()
