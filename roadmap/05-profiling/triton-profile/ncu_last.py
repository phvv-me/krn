"""Nsight Compute's counters of the last launches of a program: python ncu_last.py <python> <script> <args...>."""

import sys

from krn.profile.providers.nv import nsight

found = nsight.counters(sys.argv[1], sys.argv[2], *sys.argv[3:])
for launch in found[-3:]:
    print(f"== `{launch.kernel[:110]}`")
    for key in ("Duration", "Executed Instructions", "Warp Cycles Per Executed Instruction", "Registers Per Thread", "Block Size", "Grid Size", "Compute (SM) Throughput", "L1/TEX Cache Throughput", "Achieved Occupancy", "Theoretical Occupancy"):
        if key in launch.metrics:
            print(f"   {key:42s} {launch.metrics[key]:,.2f}")
    print("   stalls", {name: round(value, 2) for name, value in list(launch.stalls.items())[:6]})
