"""Use physical support for partial BSR tiles and ELL padding."""

from time import perf_counter_ns

from kbench.marker import preparation

from tests.bench.common.py.grouping import groups


def batch_width(plan):
    """Bound padding when many distinct row runs would serialize small GEMMs."""
    _, side, _, height, lengths = plan
    if side > 1 and height == 1 and len(lengths) > 2 and max(lengths) * len(lengths) <= 2 * sum(lengths):
        return max(lengths)
    return 0


@preparation
def pack(data, a, compressed, route):
    packed = compressed(data, a)
    start = perf_counter_ns()
    rows, count, size, side = packed[3:]
    unit = max(side, 1)
    support = a if unit == 1 else a.reshape(rows // unit, unit, -1, unit).any(axis=(1, 3))
    height, lengths = groups(support)
    if side == -1:
        lengths = (size,)
    batch = rows // (unit * height * len(lengths))
    if count != batch * height * sum(lengths) * unit**2:
        raise ValueError("Grouped rows disagree with the compressed value count")
    data.pack_ns += perf_counter_ns() - start
    plan = (rows, side, batch, height, lengths)
    data.product_route = route + ("_padded_blocks" if batch_width(plan) else "")
    return packed[:3], plan
