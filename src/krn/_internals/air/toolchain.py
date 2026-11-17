"""The Metal toolchain that turns AIR text into a metallib: `metal-as` assembles the text and `metallib` links it
into the library the Metal runtime loads. Both ship with Xcode's Metal Toolchain and are found through `xcrun` under
`DEVELOPER_DIR`, so the Command Line Tools never answer for them.
"""

import logging
import os
import platform
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from krn.errors import TargetError

from ..cuda.toolchain import PRINTER
from ..layers import RuntimeIdentity
from ..route import FRONTEND, RouteIdentity

log = logging.getLogger(__name__)

XCODE = Path("/Applications/Xcode.app/Contents/Developer")
REMEDY = "install Xcode's Metal Toolchain: xcodebuild -downloadComponent MetalToolchain"
TIMEOUT = 300  # seconds, bounding a hung assembler


class AssemblyError(RuntimeError):
    """The Metal assembler or linker refused the AIR text krn printed: the tool that refused it, and its whole output,
    which names the line."""

    def __init__(self, tool: str, source: str, log: str) -> None:
        super().__init__(f"{tool} refused the AIR text in {source}: {log}")
        self.tool, self.source, self.log = tool, source, log


def route(target: str) -> RouteIdentity:
    """The route of a metallib the printer prints as AIR text and the Metal tools build for `target`.

    The macOS release names the runtime that loads the library, so a library is built again after an update. The tools
    carry no version here: the text names its AIR version, and reading a tool's own version would cost a cache hit
    the subprocess it saves."""
    return RouteIdentity(
        frontend=FRONTEND,
        adapter="krn",
        lowering=(PRINTER,),
        native="metal-as",
        bridge="metallib",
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


def metallib(text: str, build: Path) -> Path:
    """The metallib of the AIR module `text`: written to a fresh directory under `build`, assembled with `metal-as` into
    bitcode and linked with `metallib`. The directory stays until `build` is removed, since the runtime loads the
    library from its path when a device first launches the kernel."""
    directory = Path(tempfile.mkdtemp(prefix="krn-air-", dir=build))
    source, bitcode, library = directory / "kernel.ll", directory / "kernel.air", directory / "kernel.metallib"
    source.write_text(text)
    _run("metal-as", source, bitcode)
    _run("metallib", bitcode, library)
    log.debug("linked %s", library)
    return library


def _run(name: str, source: Path, output: Path) -> None:
    """Run the Metal tool `name` on `source`, writing `output`. A non-zero exit raises AssemblyError with its
    message."""
    done = subprocess.run(
        [str(tool(name)), str(source), "-o", str(output)],
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT,
    )
    if done.returncode != 0:
        raise AssemblyError(name, source.name, (done.stderr or done.stdout).strip())
