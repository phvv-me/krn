import re
import sys
from collections.abc import Sequence
from dataclasses import replace
from functools import cache, partial
from pathlib import Path

from cuda.bindings import nvjitlink, nvvm
from cuda.core import Linker, LinkerOptions, ObjectCode
from cuda.pathfinder import find_bitcode_lib

from ....errors import CompileFailure, TargetError, first_message
from ....hw.occupancy import Multiprocessor
from ...il.llvm.flags import LATEST_IR
from .. import header_link
from ..native_compiler import Build, Linked, Starved
from ..toolchain import LIBNVVM, installed

BOUND = re.compile(r"^\.maxntid (\d+), 1, 1$", re.MULTILINE)
MINIMUM = re.compile(r"^\.minnctapersm \d+\n", re.MULTILINE)
REPORT = re.compile(r"used (\d+) registers, .*?(\d+) stack, (\d+) bytes smem, .*?(\d+) bytes lmem")
REFUSED = Linked(build=Build(ptx="", cubin=b""), registers=sys.maxsize, shared=0, local=sys.maxsize)
SLIGHT = 128
STARVED = 4


class CoreCompiler:
    """Builds PTX and cubins of NVVM IR text for one architecture, such as `sm_89`, and what a multiprocessor of it
    holds where known."""

    def __init__(self, arch: str, multiprocessor: Multiprocessor | None) -> None:
        self.arch = arch
        self.multiprocessor = multiprocessor

    def _bounded(self, text: str, ptx: str, options: LinkerOptions, blocks: int) -> Linked:
        """`ptx` linked for `blocks` a multiprocessor, or `REFUSED` where nvJitLink refuses.

        The count replaces any the PTX names. A function linked apart keeps its own registers, which the entry's
        smaller bound refuses: an f128 function's 126 against the 80 of two blocks."""
        bounded = BOUND.sub(rf"\g<0>\n.minnctapersm {blocks}", MINIMUM.sub("", ptx))
        try:
            return self._linked(text, bounded, options)
        except nvjitlink.nvJitLinkError:
            return REFUSED

    def _compiled(self, text: str, flags: Sequence[str]) -> bytes:
        """What libNVVM compiles `text` to under `flags`: PTX, or link-time IR where they ask for it.

        libdevice joins the program, since the printer calls its `__nv_*` functions and an unlinked call reaches
        nvJitLink. It is added lazily and after the kernel, so libNVVM reads the functions the kernel names alone: the
        PTX is the same and each compile on a Jetson Thor is 36 ms shorter (docs/studies/compile-targets)."""
        program = nvvm.create_program()
        kernel, library = text.encode(), _libdevice()
        try:
            nvvm.add_module_to_program(program, kernel, len(kernel), "krn.ll")
            nvvm.lazy_add_module_to_program(program, library, len(library), "libdevice.10.bc")
            try:
                nvvm.compile_program(program, len(flags), [flag.encode() for flag in flags])
            except nvvm.nvvmError as error:
                log = bytearray(nvvm.get_program_log_size(program))
                nvvm.get_program_log(program, log)
                detail = log.decode(errors="replace").rstrip("\0").strip()
                if f"{LATEST_IR} is an unsupported option" in detail:
                    raise TargetError(
                        "the NVVM IR dialect",
                        self.arch,
                        f"libNVVM rejected {LATEST_IR} ({LIBNVVM} {installed(LIBNVVM)} installed)",
                        "use krn[nvidia] from the krn environment (mb run --env krn pytest), "
                        "and run PyTorch comparisons in the bench environment",
                    ) from error
                raise CompileFailure(
                    "the libNVVM compile of the printed IR",
                    self.arch,
                    f"libNVVM refused the printed IR: {first_message(detail)}",
                    "fix the construct the log names in the printed IR, which debug.keep saves when it includes source",
                    detail,
                ) from error
            result = bytearray(nvvm.get_compiled_result_size(program))
            nvvm.get_compiled_result(program, result)
            return bytes(result)
        finally:
            nvvm.destroy_program(program)

    def _fullest(self, text: str, linked: Linked, options: LinkerOptions, shared: int) -> Linked:
        """`linked` relinked a block more a multiprocessor at a time while each relink holds one more.

        `.minnctapersm` asks ptxas for the blocks, since it fills the registers the block bound leaves it: the log
        softmax's 512 threads took 76 on GH200, one block a multiprocessor, where 64 for two took it from 325 to 233 µs
        at 10,000 squared. A relink that spills is refused, since the layer norm's spills at three blocks cost it 240
        to 260 µs. The relinks stop at the blocks of half its threads, past which fewer registers cost more than the
        warps hide: the float32 transpose's blocks of 128 took 233 µs at 9 blocks and 56 registers and 254 µs at 13
        and 32, while every kernel of the sweep was within 2% of its best unspilled time by half
        (krn-check-1206-blocks-sweep). `shared` is the dynamic shared bytes of a block."""
        bound = BOUND.search(linked.build.ptx)
        if self.multiprocessor is None or bound is None or not linked.registers:
            return linked
        threads, smem = int(bound[1]), shared + linked.shared
        ceiling = self.multiprocessor.half(threads, smem)
        fullest = linked
        while (blocks := self.multiprocessor.resident(threads, smem, fullest.registers)) < ceiling:
            trial = self._bounded(text, linked.build.ptx, options, blocks + 1)
            if trial.local > linked.local or self.multiprocessor.resident(threads, smem, trial.registers) <= blocks:
                break
            fullest = trial
        return fullest

    def _linked(self, text: str, ptx: str, options: LinkerOptions) -> Linked:
        """The cubin of `ptx`, linked with the wrappers of the functions of more than 64 bits `text` calls."""
        wide = header_link.pointed(text)
        objects = [ObjectCode.from_ptx(ptx.encode()), *([header_link.pointed_ptx(self.arch, wide)] if wide else [])]
        linker = Linker(*objects, options=options)
        build = Build(ptx=ptx, cubin=bytes(linker.link("cubin").code))
        reported = [tuple(map(int, fields)) for fields in REPORT.findall(linker.get_info_log())]
        if not reported:
            return Linked(build=build, registers=0, shared=0, local=0)
        return Linked(
            build=build,
            registers=max(registers for registers, _, _, _ in reported),
            shared=max(shared for _, _, shared, _ in reported),
            local=max(stack + local for _, stack, _, local in reported),
        )

    def _starved(self, fullest: Linked, shared: int) -> Starved | None:
        """What a relink of `fullest` for a crowded launch reads, or None for a link that is not starved.

        Starved is a link whose blocks a multiprocessor holds within a quarter of its threads (`STARVED`). `shared` is
        the dynamic shared bytes of a block."""
        bound = BOUND.search(fullest.build.ptx)
        if self.multiprocessor is None or bound is None or not fullest.registers:
            return None
        threads, smem = int(bound[1]), shared + fullest.shared
        held = self.multiprocessor.resident(threads, smem, fullest.registers)
        if held * threads * STARVED > self.multiprocessor.threads:
            return None
        return Starved(threads=threads, shared=smem, held=held, local=fullest.local)

    def build(self, text: str, flags: Sequence[str], *, lineinfo: bool, debug: bool, shared: int) -> Build:
        """The PTX and linked cubin of the NVVM IR module `text` under libNVVM `flags`, from one compile.

        `flags` are the libNVVM options the kernel's numerics select, which the backend also keeps in the cache key. The
        cubin links that PTX, bounded to the most blocks a multiprocessor holds without a spill, so both come from one
        build, which says where that link is starved, for a launch whose blocks wait (`crowded`). `lineinfo` and `debug`
        ask the PTX-to-cubin step to keep the line tables and the full debug information the flags ask libNVVM for, and
        `shared` is the dynamic shared bytes a launch gives each block, which with the registers bounds the blocks a
        multiprocessor holds."""
        functions = header_link.called(text)
        if functions:
            kernel = self._compiled(header_link.marked(text), (*flags, header_link.LINK_TIME))
            ptx = header_link.linked(self.arch, kernel, functions)
        else:
            ptx = self._compiled(text, flags).decode().rstrip("\0")
        options = LinkerOptions(arch=self.arch, lineinfo=lineinfo, debug=debug, verbose=True)
        linked = self._linked(text, ptx, options)
        if debug:
            return linked.build
        fullest = self._fullest(text, linked, options, shared)
        return replace(fullest.build, starved=self._starved(fullest, shared))

    def crowded(self, text: str, build: Build, *, lineinfo: bool) -> Build:
        """`build` linked again for a launch whose blocks wait, or `build` where no relink pays.

        `text` is the module `build` came from, and a relink is no longer `starved`. A link that leaves a
        multiprocessor at most a quarter of its threads is starved of warps to hide its loads behind once blocks wait
        for it, and a relink lets it hold more of them at once. It tries the relink for every thread and then for
        half, and takes the first that spills at most `SLIGHT` bytes more and holds more blocks: a slight spill at the
        tightest bound says the registers were ptxas filling its budget and not the kernel's need. L1_038's row norm of
        128 threads held 2 blocks at 203 registers and took 48.1 ms over 10,000 rows of 65,535 on a quarter GH200, and
        13.5 at 16 blocks, 32 registers and 16 spilled bytes, where L1_036's norm over features spills 824 bytes at 16
        blocks and went from 100 to 192 µs (PBS 4433517 and the held GH200). A launch whose blocks all fit keeps
        `build`, since no warp waits and the tighter link only costs: L1_048's mean over 100 cubed, 40 blocks there,
        took 8.4 µs at 127 registers and 23.3 at 32 with 128 spilled bytes (PBS 4434023). The relinks are made on the
        first such launch and not with the build, where they took a test of large kernels from 284 to 365 s (PBS
        4434292)."""
        starved = build.starved
        if self.multiprocessor is None or starved is None:
            return build
        options = LinkerOptions(arch=self.arch, lineinfo=lineinfo, debug=False, verbose=True)
        threads, shared = starved.threads, starved.shared
        resident = partial(self.multiprocessor.resident, threads, shared)
        counts = dict.fromkeys((self.multiprocessor.full(threads, shared), self.multiprocessor.half(threads, shared)))
        trials = (self._bounded(text, build.ptx, options, count) for count in counts if count > starved.held)
        return next(
            (
                trial.build
                for trial in trials
                if trial.local - starved.local <= SLIGHT and resident(trial.registers) > starved.held
            ),
            build,
        )


@cache
def _libdevice() -> bytes:
    """The libdevice bitcode of the installed CUDA toolkit, read once."""
    return Path(find_bitcode_lib("device")).read_bytes()
