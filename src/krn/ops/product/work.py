from collections.abc import Mapping

from ...compiler.dtypes import from_sketch
from ...facts.targets import Target
from ...hw.devices.base import Adapter
from ...types.numbers.floating import name_of
from ..candidates import Problem
from ..routes import Work, seconds
from .ours.dense import Ours


def product_seconds(adapter: Adapter, problem: Problem, *, planned: bool) -> Mapping[str, float]:
    """The seconds each measured body of a product takes for `problem` on the device, by label.

    planned: whether the seconds are a plan's, which has rows of its own."""
    if (target := adapter.target) is None:
        return {}
    function, dtype = "matmul_plan" if planned else "matmul", name_of(problem.dtypes[0])
    return seconds(adapter, function, dtype, product_work(target, adapter, problem))


def product_work(target: Target, adapter: Adapter, problem: Problem) -> Work:
    """The size of a product as its bodies' routes read it.

    krn's own kernel launches one block a tile of the output, so an output of fewer tiles than the device has compute
    units (a product deep in `k` and small in its result) leaves the rest idle."""
    size = from_sketch(problem.dtypes[0]).storage_bytes
    return Work.product(problem.shape, size, Ours.blocks(target, problem), adapter.limits.compute_units)
