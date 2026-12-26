import logging
import os
import platform
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from ...errors import TargetError
from ..layers import RuntimeIdentity
from ..nv.toolchain import PRINTER
from ..route import FRONTEND, RouteIdentity
from .constants import ASSEMBLER
from .library import packed

log = logging.getLogger(__name__)

XCODE = Path("/Applications/Xcode.app/Contents/Developer")
REMEDY = "install Xcode's Metal Toolchain: xcodebuild -downloadComponent MetalToolchain"
TIMEOUT = 300


class AssemblyError(RuntimeError):
    """The Metal assembler refused the AIR text krn printed, with its whole output, which names the line."""

    def __init__(self, source: str, log: str) -> None:
        super().__init__(f"{ASSEMBLER} refused the AIR text in {source}: {log}")
        self.source, self.log = source, log


def route(target: str) -> RouteIdentity:
    """The route of a Metal library for `target`: AIR text that Apple assembles and krn packs."""
    return RouteIdentity(
        frontend=FRONTEND,
        adapter="krn",
        lowering=(PRINTER,),
        native=ASSEMBLER,
        bridge="krn",
        runtime=RuntimeIdentity(name="metal", vendor="apple", version=platform.mac_ver()[0]),
        target=target,
    )


@cache
def tool(name: str) -> Path:
    """The path of the Metal tool `name` in the Xcode that `DEVELOPER_DIR` names. A missing tool is refused by name,
    with the remedy."""
    found = subprocess.run(
        ["xcrun", "--find", name],
        env={**os.environ, "DEVELOPER_DIR": str(XCODE)},
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT,
    )
    if found.returncode != 0 or not found.stdout.strip():
        raise TargetError(
            f"the Metal tool {name}",
            "apple",
            f"xcrun cannot find it under {XCODE}: {found.stderr.strip() or 'no path printed'}",
            REMEDY,
        )
    return Path(found.stdout.strip())


def metallib(text: str, name: str, build: Path) -> Path:
    """The Metal library of the AIR module `text`, whose one kernel is `name`.

    `metal-as` assembles the text into bitcode in a fresh directory under `build`, and krn packs it. A text the
    assembler refuses raises AssemblyError with its message."""
    directory = Path(tempfile.mkdtemp(prefix="krn-air-", dir=build))
    source, bitcode, library = directory / "kernel.ll", directory / "kernel.air", directory / "kernel.metallib"
    source.write_text(text)
    done = subprocess.run(
        [str(tool(ASSEMBLER)), str(source), "-o", str(bitcode)],
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT,
    )
    if done.returncode != 0:
        raise AssemblyError(source.name, (done.stderr or done.stdout).strip())
    library.write_bytes(packed(name, bitcode.read_bytes()))
    log.debug("packed %s", library)
    return library
