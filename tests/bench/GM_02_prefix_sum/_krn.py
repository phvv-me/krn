"""GPU MODE problem 2 in krn: the inclusive prefix sum by `krn.lib.tensor_prefix.prefix_sum`, a written multi-block scan
in three launches per level (each block scans its chunk and writes the chunk's total, the totals are scanned, and each
chunk adds the total of the chunks before it).
"""

from kbench import setup

import krn
from krn.lib.tensor_prefix import prefix_sum as krn_prefix_sum


def prefix_sum(x):
    return krn_prefix_sum(x)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(prefix_sum)(krn.tensor(x, device=device)).numpy())
