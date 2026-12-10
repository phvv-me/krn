"""The SASS of the library's line kernels on the wide tile route against hand-written kernels of one row a block: each
kernel's registers (CUPTI kernel records), its instructions by the anatomy reader's classes (`sass_table`, so
`roadmap/05-profiling/anatomy` goes on PYTHONPATH), and the Python lines that own the most of them, which krn's
listings carry (`nvdisasm --print-line-info`).

GH200 times the library's tile of 10,240 at 387 to 671 us for 10,000 rows of 10,000 (`krn-check-gh200-wide-lines`),
where `narrow_exact` took 222 (`krn-check-gh200-softmax-variants`). Static counts of fully unrolled tile code are a
cost an element; the hand-written twins split what the library's tile structure adds from what the math adds.

argv: the folder that keeps the artifacts, then ROWSxCOLS shapes."""

import logging
import re
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from sass_table import INSTRUCTION, counted

import krn
from krn import Blocks, Matrix, block, kernel, la, math
from krn import types as T
from krn.profile.providers.nv.bindings import cupti

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("mix")
NARROW = 10240
LANES = 512
LINES_SHOWN = 8
LINE = re.compile(r'//## File "([^"]+)", line (\d+)')
SHOWN = ("global load", "global store", "shared load", "shared store", "local (spill)", "fp32 math", "special function")
SHOWN += ("shuffle and vote", "barrier and fence", "branch", "integer and address", "constant load", "other")
registers: dict[str, int] = {}


@kernel
def narrow_exact[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:NARROW].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    total = weights.sum()
    inverse = 1.0 / total
    first = weights * inverse
    y[line, 0:NARROW] = math.fma(math.fma(first, -total, weights), inverse, first)


@kernel
def narrow_log[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:NARROW].to(T.f32).pad[0, 0](-math.inf)
    shifted = values - values.max()
    y[line, 0:NARROW] = shifted - math.log(math.exp(shifted).sum())


@kernel
def narrow_norm[E: T.fp](x: Matrix[E], y: Matrix[E], count: T.f32) -> None:
    line = block.index().x
    values = x[line, 0:NARROW].to(T.f32).pad[0, 0](0.0)
    shifted = values - values.sum() / count
    y[line, 0:NARROW] = shifted / math.sqrt((shifted * shifted).sum() / count + 1e-5)


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    for each in activities:
        if each.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
            registers[each.name] = each.registers_per_thread


def owners(sass: str) -> Counter[str]:
    """The instructions of a listing by the Python line nvdisasm names before them."""
    found: Counter[str] = Counter()
    where = "?"
    for text in sass.splitlines():
        if line := LINE.search(text):
            where = f"{Path(line[1]).name}:{line[2]}"
        elif (instruction := INSTRUCTION.search(text)) and instruction[3] != "NOP":
            found[where] += 1
    return found


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
keep = Path(sys.argv[1])
krn.configure(**{"cache.disk": False, "debug.keep": ["ptx", "sass", "steps"], "debug.dump_dir": str(keep)})
gpu = next(each for each in krn.devices() if each.kind == "gpu")
layer_norm = partial(la.normalize, center=math.mean, scale=partial(math.rms, eps=1e-5))
for shape in sys.argv[2:]:
    rows, cols = map(int, shape.split("x"))
    x = krn.tensor(np.random.default_rng(3).standard_normal((rows, cols)).astype(np.float32), device=gpu)
    y = krn.empty((rows, cols), dtype=T.f32, device=gpu)
    for call in (la.softmax, la.log_softmax, layer_norm):
        call(x).numpy()
    if cols <= NARROW:
        narrow_exact(x, y, launch=Blocks(rows, threads=LANES))
        narrow_log(x, y, launch=Blocks(rows, threads=LANES))
        narrow_norm(x, y, float(cols), launch=Blocks(rows, threads=LANES))
    gpu.sync()
cupti.activity_flush_all(1)
log.info("%-30s %5s %6s  %s", "kernel", "regs", "total", " ".join(f"{name[:9]:>9}" for name in SHOWN))
for path in sorted(keep.glob("*.sass")):
    sass = path.read_text()
    classes, _ = counted(sass)
    name = path.stem.rsplit("-", 1)[0]
    log.info(
        "%-30s %5d %6d  %s",
        path.stem[:30],
        next((count for launched, count in registers.items() if name in launched), 0),
        classes.total(),
        " ".join(f"{classes[label]:>9}" for label in SHOWN),
    )
    log.info("    lines %s", ", ".join(f"{where} {count}" for where, count in owners(sass).most_common(LINES_SHOWN)))
