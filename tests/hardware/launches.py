"""Each launch of krn's line functions (softmax, log softmax, layer norm), its tensor softmax and its row scan on one
device at argv shapes, beside the warm call's time (best of five, synchronized). argv: `<cpu|gpu> <f32|f16|bf16>
[--keep <folder>] <shapes>`, a shape `1000` for a square or `100x1000000` for rows by columns. On a CPU each launch
shows its kernel, grid, threads, the items a thread walks, whether an axis is an `items` loop, the blocks a chunk runs
and the chunks: a block of many threads there runs them one after another, each a frame a barrier suspends, and a grid
run as one chunk runs on one core. `--keep` compiles every kernel afresh and writes its IL, its passes and its code
to the folder (PTX on an NVIDIA card, assembly on a CPU), so two trees' code can be diffed kernel by kernel."""

import logging
import sys
import time
from functools import partial

import numpy as np

import krn
from krn import la, math
from krn import types as T
from krn.backends._cpu import CPU_WORKERS, Called

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("launches")
seen: dict[str, str] = {}
step = Called.step.func


def logged(self: Called) -> int:
    chosen = step(self)
    x, y, z, threads = self.geometry
    strided = [axis.strided for axis in self.program.kernel.space]
    seen[self.program.kernel.name] = (
        f"grid {x}x{y}x{z}, threads {threads}, items {self.items}, strided {strided}, step {chosen}, "
        f"chunks {-(-x * y * z // chosen)} for {CPU_WORKERS} workers"
    )
    return chosen


Called.step = property(logged)
FUNCTIONS = {
    "softmax": la.softmax,
    "log_softmax": la.log_softmax,
    "layer_norm": partial(la.normalize, center=math.mean, scale=partial(math.rms, eps=1e-5)),
    "tensor_softmax": lambda x: x.softmax(1),
    "cumsum": lambda x: x.cumsum(1),
}
CODE = {"nv": "ptx", "apple": "metallib", "cpu": "assembly"}  # SASS needs nvdisasm, which Miyabi lacks
kind, dtype, *rest = sys.argv[1:]
device = next(device for device in krn.devices() if device.kind == kind)
try:
    at = rest.index("--keep")
    keep = frozenset({"ir", "steps", CODE[device.target.vendor]})
    settings, shapes = {"debug.keep": keep, "debug.dump_dir": rest[at + 1]}, rest[:at] + rest[at + 2 :]
except ValueError:
    settings, shapes = {}, rest
with device, krn.configure(**{"cache.disk": False, **settings}):
    for shape in shapes:
        rows, _, cols = shape.partition("x")
        values = np.random.default_rng(0).standard_normal((int(rows), int(cols or rows))).astype(np.float32)
        x = krn.tensor(values, dtype=getattr(T, dtype))
        for title, function in FUNCTIONS.items():
            seen.clear()
            function(x)
            device.sync()
            times = []
            for _ in range(5):
                start = time.perf_counter()
                function(x)
                device.sync()
                times.append(time.perf_counter() - start)
            log.info("%s at %s in %s: %.3f ms", title, shape, dtype, min(times) * 1e3)
            for name, line in seen.items():
                log.info("    %s: %s", name, line)
