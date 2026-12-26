"""lineprobe.py [device] [MiB]: GB/s of one pass over a large array by how many adjacent elements a thread reads, and by the grid"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import krn
from gputime import gpu_us
from krn import Blocks, T, Vector, block, kernel, target, warp
from krn.facts.targets import CPU
from krn.types import f32, u32

device = [d for d in krn.devices() if not isinstance(d.target, CPU)][int(sys.argv[1]) if len(sys.argv) > 1 else 0]
size = (int(sys.argv[2]) if len(sys.argv) > 2 else 256) << 20


@kernel
def lines(x: Vector[f32], out: Vector[f32], span: u32, threads: int, run: int, steps: int) -> None:
    """A thread reads `run` adjacent elements at `steps` places a step."""
    place = block.index().x + block.index().y * 64
    first, rank, total = place * span, warp.index() * target.warp_size + warp.lane(), f32(0)
    for at in range(0, span, u32(threads * run * steps)):
        for s in range(steps):
            for j in range(run):
                total += x[first + at + (rank + u32(s * threads)) * u32(run) + u32(j)]
    out[place * u32(threads) + rank] = total


for threads in (1024, 256):
    for pieces in (128, 1024):
        found = {}
        for run, steps in ((1, 8), (1, 32), (2, 8), (4, 2), (4, 4), (4, 8), (8, 1), (8, 4), (16, 2), (32, 1)):
            step = threads * run * steps
            span = size // 4 // pieces // step * step
            if not span:
                continue
            x = krn.zeros((pieces * span,), dtype=T.f32, device=device)
            out = krn.zeros((pieces * threads,), dtype=T.f32, device=device)
            launch = Blocks(64, pieces // 64, threads=threads)

            def call():
                lines(x, out, span, threads, run, steps, launch=launch)

            found[f"{run}x{steps}"] = round(pieces * span * 4 / gpu_us(device, call, 2) / 1e3)
        print(device.target.arch, size >> 20, "MiB", threads, "threads", pieces, "blocks", found, flush=True)
