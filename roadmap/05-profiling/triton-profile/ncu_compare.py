"""Nsight Compute's counters of a krn product and a Triton product of one shape, side by side.

python ncu_compare.py <bench python> -- <krn args> -- <triton args>
"""

import subprocess
import sys

from krn.profile.providers.nv import nsight


def show(label: str, found) -> None:
    last = found[-1]
    print(f"== {label}: {len(found)} launches, the last of `{last.kernel[:60]}`")
    metrics = last.metrics
    for key in (
        "Duration", "Executed Instructions", "Warp Cycles Per Executed Instruction", "L1/TEX Hit Rate", "L2 Hit Rate",
        "Achieved Occupancy", "Theoretical Occupancy", "Registers Per Thread", "Block Size", "Grid Size",
        "Static Shared Memory Per Block", "Dynamic Shared Memory Per Block", "Compute (SM) Throughput", "Memory Throughput",
        "DRAM Throughput", "L1/TEX Cache Throughput", "L2 Cache Throughput", "Shared Memory Configuration Size",
        "Block Limit Registers", "Block Limit Shared Mem", "Executed Ipc Active", "Issue Slots Busy",
    ):  # fmt: skip
        if key in metrics:
            print(f"   {key:42s} {metrics[key]:,.2f}")
    print("   stalls", {name: round(value, 2) for name, value in list(last.stalls.items())[:6]})


bench_python = sys.argv[1]
rest = sys.argv[2:]
first = rest.index("--")
second = rest.index("--", first + 1)
krn_args, triton_args = rest[first + 1 : second], rest[second + 1 :]
show("krn", nsight.counters(sys.executable, "krn_launch.py", *krn_args))
show("triton", nsight.counters(bench_python, "triton_launch.py", *triton_args))
