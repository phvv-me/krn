"""krn's transpose, GELU, softmax, log softmax and layer norm at 10,000 squared on the GPU, every kernel linked for one
count of resident blocks a multiprocessor (`.minnctapersm`, over `register-bound.diff`'s build): each kernel's threads,
registers, stack and local bytes, the blocks a multiprocessor holds, and its least device time of 20 calls (CUPTI), in
float32 and bfloat16.

`register-bound` raised the float32 transpose from 9 blocks to 16 and cost it 233 to 255 us on GH200, while two blocks
for the log softmax's one took it from 324 to 234. One process a count, so the curve of each kernel's time against its
blocks says where the relink should stop.

argv: the blocks, 0 for the build without a relink and -1 for register-bound's own choice."""

import logging
import re
import sys
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np
from cuda.bindings import nvjitlink
from cuda.core import LinkerOptions

import krn
from krn import Tiles, la, math
from krn._internals.cuda.core_compiler import BOUND, CoreCompiler
from krn._internals.cuda.native_compiler import Linked
from krn.profile.providers.nv.bindings import cupti
from tests.bench.GM_07_transpose._krn import transpose
from tests.bench.L1_026_gelu._krn import ACC, TILE, gelu

if TYPE_CHECKING:
    from cupti.records import RawActivity

ENTRY = re.compile(r"\.entry (\w+)\(")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
target = int(sys.argv[1])
fullest = CoreCompiler._fullest
built: dict[str, str] = {}


def forced(self: CoreCompiler, text: str, linked: Linked, options: LinkerOptions, shared: int) -> Linked:
    """`linked` relinked for `target` blocks, or as many as a multiprocessor holds where it holds fewer, whatever it
    spills, with what the linker reported kept by entry."""
    chosen = linked
    if target < 0:
        chosen = fullest(self, text, linked, options, shared)
    elif target and (bound := BOUND.search(linked.build.ptx)) and self.multiprocessor:
        blocks = min(target, self.multiprocessor.full(int(bound[1]), shared + linked.shared))
        try:
            chosen = self._linked(text, BOUND.sub(rf"\g<0>\n.minnctapersm {blocks}", linked.build.ptx), options)
        except nvjitlink.nvJitLinkError as error:
            log.info("refused %d blocks: %s", blocks, error)
    if (bound := BOUND.search(chosen.build.ptx)) and self.multiprocessor:
        threads, smem = int(bound[1]), shared + chosen.shared
        held = self.multiprocessor.resident(threads, smem, chosen.registers)
        for name in ENTRY.findall(chosen.build.ptx):
            built[name] = (
                f"{threads} threads, {linked.registers} -> {chosen.registers} registers, local {linked.local} -> "
                f"{chosen.local}, {held} blocks of {self.multiprocessor.full(threads, smem)}"
            )
    return chosen


CoreCompiler._fullest = forced
launches: list[tuple[str, int]] = []


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities: Sequence[RawActivity]) -> None:
    launches.extend((a.name, a.end - a.start) for a in activities if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL)


def transposed(x: krn.Tensor) -> krn.Tensor:
    out = krn.empty((x.shape[1], x.shape[0]), dtype=x.dtype)
    transpose(x, out, launch=Tiles(out.shape, (64, 64)))
    return out


def gelu_of(x: krn.Tensor) -> krn.Tensor:
    out = krn.empty(x.shape, dtype=x.dtype)
    gelu(x, out, ACC, launch=Tiles(out.shape, TILE))
    return out


FUNCTIONS: dict[str, Callable[[krn.Tensor], krn.Tensor]] = {
    "transpose": transposed,
    "gelu": gelu_of,
    "softmax": la.softmax,
    "log_softmax": la.log_softmax,
    "layer_norm": partial(la.normalize, center=math.mean, scale=partial(math.rms, eps=1e-5)),
}


def least(function: Callable[[krn.Tensor], krn.Tensor], x: krn.Tensor) -> dict[str, int]:
    """Each kernel's least nanoseconds over 20 calls."""
    function(x).numpy()
    cupti.activity_flush_all(1)
    launches.clear()
    for _ in range(20):
        y = function(x)
    y.numpy()
    cupti.activity_flush_all(1)
    fastest: dict[str, int] = {}
    for name, ns in launches:
        fastest[name] = min(ns, fastest.get(name, ns))
    return fastest


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
krn.configure(**{"cache.disk": False})
gpu = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(3)
with gpu:
    for kind, host in {"f32": np.float32, "bf16": ml_dtypes.bfloat16}.items():
        x = krn.tensor((rng.standard_normal((10000, 10000)) * 8.0).astype(np.float32).astype(host))
        for title, function in FUNCTIONS.items():
            for name, ns in least(function, x).items():
                log.info("blocks %d %s-%s %s: %.1f us, %s", target, title, kind, name, ns / 1e3, built.get(name, "?"))
