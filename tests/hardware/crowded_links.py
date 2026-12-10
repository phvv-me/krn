"""Runs a probe and logs each starved kernel's crowded link and which link its launches took.

A build says where its link is starved of resident blocks, a launch of more blocks than the device's multiprocessors
hold of it at once asks for the kernel's crowded link (`CudaPythonBackend._crowded`), and the compiler relinks the
build for it on the first such launch (`CoreCompiler.crowded`). This wraps the relink and the device's load for the
run of another script. After it, one line a relinked kernel gives the blocks a multiprocessor held of the build's own
link, and the registers and local bytes of the crowded one or that no relink paid, and one line a starved kernel and
link gives the launches encoded on it. The disk cache is off, so each run links its own kernels. Only a tree with
`waiting-blocks.diff` runs it, and `forced_blocks.py -1` may run it in turn.

argv: the script, then the script's own arguments. Run as the script is run."""

import logging
import re
import runpy
import sys
from collections import Counter

from cuda.core import LinkerOptions

import krn
from krn._internals.cuda.core_compiler import CoreCompiler
from krn._internals.cuda.native_compiler import Build, Linked
from krn._internals.cuda.native_kernel import NativeKernel
from krn.backends._cuda_python import CROWDED, Program
from krn.runtime.cuda_backend import CUDADevice

ENTRY = re.compile(r"\.entry (\w+)\(")
log = logging.getLogger("crowded")


class Watch:
    """The crowded links the compiler made and the link each encoded launch of a starved kernel took."""

    def __init__(self) -> None:
        self.bounded, self.crowded, self.load = CoreCompiler._bounded, CoreCompiler.crowded, CUDADevice.load
        self.last: Linked | None = None
        self.relinks: dict[str, str] = {}
        self.taken: Counter[tuple[str, str]] = Counter()

    def loaded(self, device: CUDADevice, program: Program) -> NativeKernel:
        """The kernel a launch runs, counted by name and link where the kernel's own link is starved."""
        if program.key.endswith(CROWDED):
            self.taken[program.kernel.name, "crowded"] += 1
        elif program.held:
            self.taken[program.kernel.name, f"own, {program.held} blocks a multiprocessor"] += 1
        return self.load(device, program)

    def relinked(self, compiler: CoreCompiler, text: str, build: Build, *, lineinfo: bool) -> Build:
        """The crowded link of `build`, noted with the relink it is, which is the last one made."""
        crowded = self.crowded(compiler, text, build, lineinfo=lineinfo)
        last, starved = self.last, build.starved
        if starved is not None and last is not None:
            took = f"{last.registers} registers, local {starved.local} -> {last.local}"
            line = f"held {starved.held} blocks, {'no relink pays' if crowded is build else took}"
            self.relinks.update(dict.fromkeys(ENTRY.findall(build.ptx), line))
        return crowded

    def tried(self, compiler: CoreCompiler, text: str, ptx: str, options: LinkerOptions, blocks: int) -> Linked:
        """The relink for `blocks`, remembered as the last one made."""
        self.last = self.bounded(compiler, text, ptx, options, blocks)
        return self.last


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    watch = Watch()
    CoreCompiler._bounded = lambda compiler, text, ptx, options, blocks: watch.tried(
        compiler, text, ptx, options, blocks
    )
    CoreCompiler.crowded = lambda compiler, text, build, *, lineinfo: watch.relinked(
        compiler, text, build, lineinfo=lineinfo
    )
    CUDADevice.load = lambda device, program: watch.loaded(device, program)
    krn.configure(**{"cache.disk": False})
    sys.argv = sys.argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        for name, line in watch.relinks.items():
            log.info("crowded %s: %s", name, line)
        for (name, link), count in sorted(watch.taken.items()):
            log.info("took %s %s: %d launches", name, link, count)


main()
