"""Nsight Compute's counters of the launches of torch._scaled_mm: python ncu_torch.py <bench python> <m>."""

import sys

from krn.profile.providers.nv import nsight

found = nsight.counters(sys.argv[1], "torch_launch.py", sys.argv[2])
for launch in found[-2:]:
    print(f"== `{launch.kernel[:110]}`")
    for key in ("Duration", "Executed Instructions", "Warp Cycles Per Executed Instruction", "Registers Per Thread", "Block Size", "Grid Size", "Compute (SM) Throughput", "L1/TEX Cache Throughput", "Achieved Occupancy", "Theoretical Occupancy"):
        if key in launch.metrics:
            print(f"   {key:42s} {launch.metrics[key]:,.2f}")
    print("   stalls", {name: round(value, 2) for name, value in list(launch.stalls.items())[:6]})
