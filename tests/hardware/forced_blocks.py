"""Runs a probe with every kernel linked for one count of resident blocks a multiprocessor, whatever it spills.

`CoreCompiler._fullest` relinks a kernel a block more a multiprocessor at a time and refuses a relink that spills.
This replaces it for the run of another script, so the kernel's time at each count is read with what the count cost
in registers, stack and local bytes: 0 keeps the first link and -1 the build's own choice. The disk cache is off, so
each run links its own kernels. After the script it logs, by entry, the threads, the registers and the local bytes
before and after, and the blocks held of those a multiprocessor could hold.

argv: the blocks, the script, then the script's own arguments. Run as the script is run."""

import logging
import re
import runpy
import sys

from cuda.bindings import nvjitlink
from cuda.core import LinkerOptions

import krn
from krn._internals.cuda.core_compiler import BOUND, CoreCompiler
from krn._internals.cuda.native_compiler import Linked

ENTRY = re.compile(r"\.entry (\w+)\(")
log = logging.getLogger("blocks")


class Forced:
    """The relink of every kernel for `target` blocks, or as many as a multiprocessor holds where it holds fewer."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.fullest = CoreCompiler._fullest
        self.built: dict[str, str] = {}

    def __call__(
        self, compiler: CoreCompiler, text: str, linked: Linked, options: LinkerOptions, shared: int
    ) -> Linked:
        chosen = self._chosen(compiler, text, linked, options, shared)
        bound = BOUND.search(chosen.build.ptx)
        if bound and compiler.multiprocessor:
            threads, smem = int(bound[1]), shared + chosen.shared
            held = compiler.multiprocessor.resident(threads, smem, chosen.registers)
            for name in ENTRY.findall(chosen.build.ptx):
                self.built[name] = (
                    f"{threads} threads, {linked.registers} -> {chosen.registers} registers, local {linked.local} -> "
                    f"{chosen.local}, {held} blocks of {compiler.multiprocessor.full(threads, smem)}"
                )
        return chosen

    def _chosen(self, compiler: CoreCompiler, text: str, linked: Linked, options: LinkerOptions, shared: int) -> Linked:
        """`linked` as the build chooses it for a target of -1, as it is for 0, else relinked for the target."""
        bound = BOUND.search(linked.build.ptx)
        if self.target < 0:
            return self.fullest(compiler, text, linked, options, shared)
        if not self.target or not bound or not compiler.multiprocessor:
            return linked
        blocks = min(self.target, compiler.multiprocessor.full(int(bound[1]), shared + linked.shared))
        try:
            return compiler._linked(text, BOUND.sub(rf"\g<0>\n.minnctapersm {blocks}", linked.build.ptx), options)
        except nvjitlink.nvJitLinkError as error:
            log.info("refused %d blocks: %s", blocks, error)
            return linked


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    forced = Forced(int(sys.argv[1]))
    CoreCompiler._fullest = lambda compiler, text, linked, options, shared: forced(
        compiler, text, linked, options, shared
    )
    krn.configure(**{"cache.disk": False})
    sys.argv = sys.argv[2:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        for name, line in forced.built.items():
            log.info("blocks %d %s: %s", forced.target, name, line)


main()
