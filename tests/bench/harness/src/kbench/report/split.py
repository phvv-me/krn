"""The same-machine split of GPU and CPU: for each machine and example, the best correct GPU row and the best correct
CPU row at the largest size class where both have one, so the two timings are of one size class. The ratio is GPU speed
over CPU speed, so 2.00 means the GPU row is twice as fast and a ratio below 1 means it is slower. The geomean over the
examples gives each machine a single figure."""

from collections.abc import Sequence

from .._values import value
from ..placement import RanOn
from .markdown import table
from .model import Benchmarks, Measurement, geomean, size_of
from .pages.common import link


@value
class Split:
    """One machine's CPU and GPU rows for an example at one size class, and how many times faster the GPU row is."""

    host: str
    example: str
    size: str
    cpu: Measurement
    gpu: Measurement
    ratio: float


def splits(bench: Benchmarks) -> list[Split]:
    """The split of every machine and example that has a correct row on both devices at some size class."""
    found = []
    for host in bench.hosts:
        for example in bench.examples:
            for size in sorted(bench.sizes(host, example), key=size_of, reverse=True):
                row = _pair(bench.recorded(host, example, size), host, example, size)
                if row is not None:
                    found.append(row)
                    break
    return found


def split_lines(bench: Benchmarks) -> list[str]:
    """The Markdown lines of the split: one row per example, one column per machine, and the geomean row last."""
    by_key = {(row.host, row.example): row for row in splits(bench)}
    columns = ["Example", *[_heading(bench, host) for host in bench.hosts]]
    rows = [
        [link(example, f"examples/{example}.md"), *[_cell(by_key.get((host, example))) for host in bench.hosts]]
        for example in bench.examples
    ]
    rows.append(["Geomean", *[_geomean(by_key, host) for host in bench.hosts]])
    return table(columns, set(), rows)


def _pair(rows: Sequence[Measurement], host: str, example: str, size: str) -> Split | None:
    cpu = _fastest(rows, RanOn.CPU)
    gpu = _fastest(rows, RanOn.GPU)
    if cpu is None or gpu is None or cpu.ns is None or gpu.ns is None:
        return None
    return Split(host=host, example=example, size=size, cpu=cpu, gpu=gpu, ratio=cpu.ns / gpu.ns)


def _fastest(rows: Sequence[Measurement], ran_on: RanOn) -> Measurement | None:
    correct = [m for m in rows if m.line is ran_on and m.verified and m.ns is not None]
    return min(correct, key=lambda m: m.ns or 0.0, default=None)


def _heading(bench: Benchmarks, host: str) -> str:
    gpu = next(hw.label for hw in bench.hardware if hw.host == host and hw.ran_on is RanOn.GPU)
    cpu = next(hw.label for hw in bench.hardware if hw.host == host and hw.ran_on is RanOn.CPU)
    return f"{gpu} over {cpu}"


def _cell(row: Split | None) -> str:
    if row is None:
        return "no pair"
    return f"{row.ratio:,.2f}x at {row.size} ({row.gpu.language} on GPU, {row.cpu.language} on CPU)"


def _geomean(by_key: dict[tuple[str, str], Split], host: str) -> str:
    ratios = [row.ratio for (row_host, _), row in by_key.items() if row_host == host]
    figure = geomean(ratios)
    return "no pair" if figure is None else f"{figure:,.2f}x over {len(ratios)} examples"
