"""Entry point of `python -m kbench.reference`: write reference code beside a benchmark folder and compare it."""

import logging
import re
import sys
import zlib
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import cyclopts

from . import air
from .fingerprint import HEADER, Fingerprint

APP = cyclopts.App(help=__doc__)
log = logging.getLogger("kbench.reference")
_FOLDER = "reference"


@APP.command
def compare(folder: Path) -> None:
    """Log the fingerprint of every reference file of a benchmark folder, one row each.

    folder: a benchmark folder with a `reference` folder of `.ll` and `.sass` files.
    """
    files = sorted((folder / _FOLDER).glob("*.ll")) + sorted((folder / _FOLDER).glob("*.sass"))
    rows = [(file.name, *_fingerprint(file).row()) for file in files]
    widths = [max(len(cell) for cell in column) for column in zip(("file", *HEADER), *rows, strict=True)]
    for row in (("file", *HEADER), *rows):
        log.info("%s", "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


@APP.command
def krn(folder: Path, kept: Path, target: str = "apple_m4") -> None:
    """Copy what krn kept of its launches into a benchmark folder: the text it printed and, from a card, the SASS.

    An Apple target's text is written a second time after the optimizer, the form a library's shipped AIR has.

    folder: the benchmark folder whose krn version ran with KRN_DEBUG_KEEP=source,sass and KRN_DEBUG_DUMP_DIR=kept.
    kept: the directory krn saved its `.ll` and `.sass` files in.
    target: the target the launches ran on, which names the files.
    """
    sources = sorted(found for found in kept.iterdir() if found.suffix in (".ll", ".sass"))
    builds = Counter((source.stem.rsplit("-", 1)[0], source.suffix) for source in sources)
    for source in sources:
        kernel = source.stem.rsplit("-", 1)[0]
        name = (
            kernel if builds[kernel, source.suffix] == 1 else source.stem
        )  # two builds of one kernel keep their digests
        mark = "; " if source.suffix == ".ll" else "// "
        header = f"{mark}krn {version('krn')}, kernel {name}, target {target}, as built for the launch\n"
        _write(folder, f"krn.{target}.{name}{source.suffix}", header + source.read_text())
        if source.suffix == ".ll" and target.startswith("apple"):
            tuned = header.replace("as built for the launch", "after metal-opt -O2") + air.optimized(source.read_text())
            _write(folder, f"krn.{target}.{name}.O2.ll", tuned)


@APP.command
def mlx(folder: Path, library: Path, *functions: str, target: str = "apple_m4", sources: Path | None = None) -> None:
    """Write the AIR of MLX kernels into a benchmark folder, one file a function.

    folder: the benchmark folder the kernels are the MLX route of.
    library: the `mlx.metallib` of an installed MLX, in `site-packages/mlx/lib`.
    functions: the names MLX gives the kernels, such as block_softmax_float32.
    target: the target the comparison is for, which names the files.
    sources: the directory `--reference-sources` wrote, for the kernels MLX compiled at run time.
    """
    release = next((found.name.split("-")[1] for found in library.parents[2].glob("mlx-*.dist-info")), "unknown")
    stamp = datetime.now(UTC).date().isoformat()
    found = air.functions(library, functions)
    for name, text in found.items():
        header = f"; MLX {release} (MIT license), function {name} of mlx.metallib, read with metal-objdump on {stamp}\n"
        _write(folder, f"mlx.{target}.{name}.ll", header + text)
    modules = [air.compiled(kept.read_text()) for kept in sorted(sources.glob("*.metal.txt"))] if sources else []
    for name in sorted(set(functions) - set(found)):
        text = next((body for module in modules if (body := air.function(module, name)) is not None), None)
        if text is None:
            log.info("%s is in neither %s nor a kept source", name[:60], library.name)
            continue
        header = (
            f"; MLX {release} (MIT license), a kernel it generated at run time, compiled with metal -O2 on {stamp}\n"
        )
        short = f"compiled_{zlib.crc32(name.encode()):08x}"
        _write(folder, f"mlx.{target}.{short}.ll", header + f"; {name}\n" + text)


@APP.command
def route(folder: Path, name: str, kept: Path, *, target: str, note: str) -> None:
    """Copy another route's kept code into a benchmark folder: its LLVM text and its SASS listings.

    folder: the benchmark folder the code is a route of.
    name: the route, such as triton, which opens each file's name.
    kept: the directory holding the route's `.ll` and `.sass` files, one a kernel.
    target: the target the code was built for, which names the files.
    note: where the code came from, written as each file's first line.
    """
    for source in sorted(found for found in kept.iterdir() if found.suffix in (".ll", ".sass")):
        mark = "; " if source.suffix == ".ll" else "// "
        _write(folder, f"{name}.{target}.{source.stem}{source.suffix}", f"{mark}{note}\n" + source.read_text())


@APP.command
def study(root: Path, *folders: str) -> None:
    """Log the fingerprints of several benchmark folders as one table, a block a folder.

    root: the directory that holds the benchmark folders.
    folders: the folders to list, each with a `reference` folder.
    """
    for folder in folders:
        log.info("\n%s", folder)
        compare(root / folder)


def _fingerprint(file: Path) -> Fingerprint:
    """The fingerprint of a reference file, whose name ends in the kernel it holds and, for two builds, a digest."""
    text = file.read_text()
    if file.suffix == ".sass":
        return Fingerprint.sass(text)
    kernel = file.name.split(".", 2)[2].removesuffix(".ll").removesuffix(".O2")
    return Fingerprint.llvm(text, re.sub(r"-[0-9a-f]{8}$", "", kernel))


def _write(folder: Path, name: str, text: str) -> None:
    target = folder / _FOLDER / name
    target.parent.mkdir(exist_ok=True)
    target.write_text(text)
    log.info("wrote %s", target)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    APP()
