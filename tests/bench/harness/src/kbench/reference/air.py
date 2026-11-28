"""The Metal tools that read and normalize AIR: `metal-objdump` disassembles a metallib into the LLVM text of each
function, and `metal-opt` runs the optimizer krn's unoptimized text and a library's optimized text are compared after.
Both ship with Xcode's Metal Toolchain and are found through `xcrun` under `DEVELOPER_DIR`."""

import os
import re
import subprocess
import tempfile
from collections.abc import Collection
from pathlib import Path

XCODE = Path("/Applications/Xcode.app/Contents/Developer")
_SECTION = re.compile(r"^0x[0-9a-f]+ -- (.+):$")
_SECONDS = 600


def functions(metallib: Path, names: Collection[str]) -> dict[str, str]:
    """The LLVM text of those of `names` that a metallib defines, each the module that defines it.

    The whole library is disassembled as a stream, since the tool has no working filter, and only the wanted sections
    are kept: MLX's 17,248 functions are half a gigabyte of text."""
    command = ["xcrun", "metal-objdump", "--disassemble-all", str(metallib)]
    kept: dict[str, list[str]] = {}
    current: list[str] | None = None
    with subprocess.Popen(command, env=_environment(), stdout=subprocess.PIPE, text=True) as tool:
        for line in tool.stdout or ():
            if found := _SECTION.match(line):
                current = kept.setdefault(found.group(1), []) if found.group(1) in names else None
            elif current is not None:
                current.append(line)
    return {name: "".join(lines) for name, lines in kept.items()}


def compiled(source: str) -> str:
    """The LLVM text of Metal source a library generated at run time, from Apple's compiler at -O2.

    The source is the library's own, kept as text by `kbench.reference.names`; nothing here writes Metal source."""
    with tempfile.TemporaryDirectory(prefix="kbench-air-") as folder:
        kept = Path(folder, "kernel.metal")
        kept.write_text(source)
        command = ["xcrun", "metal", "-w", "-O2", "-S", "-emit-llvm", str(kept), "-o", "-"]
        done = subprocess.run(
            command, env=_environment(), capture_output=True, text=True, check=False, timeout=_SECONDS
        )
    if done.returncode:
        raise ValueError(f"metal refused the source: {done.stderr.strip()[:400]}")
    return done.stdout


def function(module: str, name: str) -> str | None:
    """The text of the function `name` of an LLVM module, from its `define` to its closing brace, or None."""
    if (found := re.search(rf"^define [^\n]*@{re.escape(name)}\(", module, re.MULTILINE)) is None:
        return None
    return module[found.start() : module.index("\n}\n", found.start()) + 3]


def optimized(text: str, level: str = "-O2") -> str:
    """LLVM text after the Metal optimizer at `level`, the form a library's shipped code already has."""
    done = subprocess.run(
        ["xcrun", "metal-opt", level, "-S", "-", "-o", "-"],
        input=text,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
        timeout=_SECONDS,
    )
    if done.returncode:
        raise ValueError(f"metal-opt refused the text: {done.stderr.strip()[:400]}")
    return done.stdout


def _environment() -> dict[str, str]:
    return {**os.environ, "DEVELOPER_DIR": str(XCODE)}
