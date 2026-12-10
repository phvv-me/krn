from kbench import setup

from tests.bench.common.py.block_operands import measure, place_inputs


def masked_cumsum(x, mask):
    return x.cumsum(1, where=mask >= 0.5)


@setup
def check(data, bench, device):
    (x, *rest), unpack = place_inputs(data, device)
    match data.params["scan"]:
        case "cumprod":
            out = measure(bench, unpack, x.cumprod, 1)
        case "reverse":
            out = measure(bench, unpack, x.cumsum, 1, reverse=True)
        case "exclusive":
            out = measure(bench, unpack, x.cumsum, 1, exclusive=True)
        case "masked":
            out = measure(bench, unpack, masked_cumsum, x, *rest)
        case other:
            raise ValueError(f"unknown row scan {other!r}")
    data.check(out.numpy())
