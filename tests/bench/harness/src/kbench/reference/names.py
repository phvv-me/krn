"""A pytest plugin that records which Metal functions a session asks a library for, so the kernels a library route
ran are named by the run and not by hand: `-p kbench.reference.names --reference-names FILE`. A library such as MLX
looks each kernel up by name once a process (`newFunctionWithName:`), so one session a folder and size names that
folder's kernels. The names are written to FILE, one a line, in the order they were asked for. A kernel the library
generates at run time is compiled from source (`newLibraryWithSource:`), and `--reference-sources DIR` keeps each source
as text, which `kbench.reference mlx --sources DIR` compiles to AIR with Apple's compiler."""

from pathlib import Path

import Metal
import objc
import pytest

_names: list[str] = []
_sources: list[str] = []


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--reference-names", metavar="FILE", help="write the Metal function names the session looked up")
    parser.addoption(
        "--reference-sources", metavar="DIR", help="write the Metal source the session compiled at run time"
    )


def pytest_configure(config: pytest.Config) -> None:
    """Replace the library's function lookup with one that notes the name and calls the original."""
    if config.getoption("reference_names") is None:
        return
    library = objc.lookUpClass("_MTLLibrary")
    original = library.instanceMethodForSelector_(b"newFunctionWithName:")

    def noted(self, name):  # an Objective-C method: PyObjC passes and returns proxies, which have no stubs
        _names.append(str(name))
        return original(self, name)

    objc.classAddMethods(library, [objc.selector(noted, selector=b"newFunctionWithName:", signature=b"@@:@")])
    device = type(Metal.MTLCreateSystemDefaultDevice())
    compile_source = device.instanceMethodForSelector_(b"newLibraryWithSource:options:error:")

    def compiled(self, source, options, error):  # a kernel a library generates at run time, such as a fused MLX graph
        _sources.append(str(source))
        return compile_source(self, source, options, error)

    selector = objc.selector(compiled, selector=b"newLibraryWithSource:options:error:", signature=b"@@:@@^@")
    objc.classAddMethods(device, [selector])


def pytest_sessionfinish(session: pytest.Session) -> None:
    if (target := session.config.getoption("reference_names")) is not None:
        Path(target).write_text("".join(f"{name}\n" for name in dict.fromkeys(_names)))
    if (folder := session.config.getoption("reference_sources")) is not None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        for index, source in enumerate(dict.fromkeys(_sources)):
            Path(folder, f"{index}.metal.txt").write_text(source)
