"""Feature folder M1 (float64 matmul) in MLX: refused by name. MLX runs float64 on the CPU only, and the Apple GPU it
runs on has no float64 units, so a float64 product on the GPU cannot run."""

from kbench import setup
from kbench.plugin import NamedRefusal


@setup
def check(data, bench):
    raise NamedRefusal("unsupported: MLX has no float64 on the GPU (the Apple GPU has no float64 units)")
