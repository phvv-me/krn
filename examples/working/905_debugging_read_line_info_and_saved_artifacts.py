"""Line information and saved artifacts of a device build: the device text names the Python line of each statement

Every build keeps its line tables: each instruction gets a `!dbg` location at the Python line of its statement, in NVVM
on NVIDIA and in AIR on Apple. On NVIDIA libNVVM carries them into the PTX as `.loc` directives, and nvdisasm prints
them beside the SASS as `//## File` lines; Metal keeps no PTX or SASS. The artifacts a compile keeps are saved under
their names with `KRN_DEBUG_KEEP` or a `Debug` object, and the saved files are read back here, so the example checks
the same kernel at each stage of the build.

Milestone: 5
Topics: line info, artifacts, SASS, inspection
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
import tempfile
from pathlib import Path

import krn
from krn import Vector, grid, kernel, math
from krn import types as T
from krn.debug import Artifact, Debug, capture, inspect_kernel

log = logging.getLogger("905_debugging_read_line_info_and_saved_artifacts")


@kernel
def scale_and_shift(a: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = math.fma(a, x[i], 1.0)


def main() -> None:
    target = krn.device().target
    level = f"[device {target.arch}]"
    ir = capture(scale_and_shift, target=target)

    lined = inspect_kernel(ir, target, artifacts=frozenset({Artifact.SOURCE})).source
    assert "!dbg" in lined and Path(__file__).name in lined
    log.info("%s %d device instructions name a line of this file", level, lined.count(", !dbg "))

    if target.vendor in ("apple", "cpu"):
        # Metal and the host have no PTX, CUBIN or SASS: their builds keep the device text (AIR, or the host's LLVM IR),
        # which carries the same line tables.
        marker = "!air.kernel" if target.vendor == "apple" else "define void @scale_and_shift("
        assert lined.startswith("target datalayout") and marker in lined, lined[:200]
        kept = frozenset({Artifact.IR, Artifact.SOURCE})
        suffixes = {".ir", ".ll"}
    else:
        inspection = inspect_kernel(ir, target, artifacts=frozenset({Artifact.PTX, Artifact.SASS}))
        assert ".loc" in inspection.ptx and Path(__file__).name in inspection.ptx
        assert ".text.scale_and_shift" in inspection.sass and "//## File" in inspection.sass, inspection.sass
        assert Path(__file__).name in inspection.sass
        log.info(
            "%s the PTX has %d .loc lines and the SASS %d instruction lines with their Python lines",
            level,
            inspection.ptx.count(".loc"),
            inspection.sass.count("//## File"),
        )
        kept = frozenset({Artifact.IR, Artifact.SOURCE, Artifact.PTX, Artifact.CUBIN})
        suffixes = {".ir", ".ll", ".ptx", ".cubin"}
    with tempfile.TemporaryDirectory(prefix="krn-keep-") as folder:
        saved_inspection = inspect_kernel(ir, target, debug=Debug(keep=kept, dump_dir=Path(folder)))
        saved = {path.name: path.stat().st_size for path in Path(folder).iterdir()}
        assert {name.split("-")[0] for name in saved} == {"scale_and_shift"}, saved
        assert {Path(name).suffix for name in saved} == suffixes, saved
        assert all(saved.values()), saved
        assert saved_inspection.source == lined
        if target.vendor not in ("apple", "cpu"):
            assert f".target {target.arch}" in saved_inspection.ptx
            assert saved_inspection.cubin.startswith(b"\x7fELF")
        listing = ", ".join(f"{name} ({size} bytes)" for name, size in sorted(saved.items()))
        log.info("%s saved and read back: %s", level, listing)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
