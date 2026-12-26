import atexit
import inspect
import sys
import tempfile
from collections.abc import Mapping
from enum import StrEnum, auto
from functools import cache
from hashlib import sha256
from importlib import import_module, invalidate_caches
from pathlib import Path
from textwrap import dedent
from types import ModuleType
from typing import TYPE_CHECKING, Self

from ._internals.annotations import signature
from ._internals.dataclass import node, value
from .errors import SettingError

if TYPE_CHECKING:
    from .compiler.ir import Kernel
    from .facts.targets import Target
    from .frontend.geometry import Blocks, Geometry
    from .frontend.kernel import Kernel as Source
    from .runtime.api import Device, HostArgument

type Row = tuple[str, str, str]

_TEXTS: dict[str, str] = {}


class Artifact(StrEnum):
    """What a compilation can leave behind for inspection."""

    IR = auto()
    SOURCE = auto()
    PTX = auto()
    CUBIN = auto()
    SASS = auto()
    METALLIB = auto()
    ASSEMBLY = auto()
    STEPS = auto()


@node
class Explanation:
    """What a call would launch, read without a launch: its plan, and what the compiler and the device chose and why.

    A row is what was chosen, the choice and the reason."""

    kernel: str
    target: str = ""
    space: tuple[str, ...] = ()
    geometry: str = ""
    decisions: tuple[Row, ...] = ()
    algorithm: str = ""
    cache: str = ""
    steps: tuple[Row, ...] = ()
    regions: tuple[Row, ...] = ()
    placement: tuple[Row, ...] = ()
    signature: tuple[Row, ...] = ()
    threads: int = 0
    passes: int = 0
    parallelism: tuple[Row, ...] = ()
    planned: str = ""
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    bodies: tuple[str, ...] = ()
    workspace_bytes: int = 0
    grids: tuple[Blocks, ...] = ()
    shared_bytes: tuple[int | None, ...] = ()

    def __str__(self) -> str:
        named = {
            "reads": ", ".join(self.reads),
            "writes": ", ".join(self.writes),
            "algorithm": self.algorithm,
            "space": "; ".join(self.space),
            "launch": self.geometry,
            "cache": self.cache,
        }
        rows = [
            ("kernel", self.kernel, self.target),
            *self.placement,
            *self.signature,
            *((name, text, "") for name, text in named.items() if text),
            *self.parallelism,
            *self.decisions,
            *self.steps,
            *self.regions,
        ]
        width = max(len(name) for name, _, _ in rows)
        table = "\n".join(f"{name:<{width}}  {value}  {why}".rstrip() for name, value, why in rows)
        return f"{table}\n\nplanned IL\n{self.planned}" if self.planned else table


_KEEP_CHOICES = "ir, source, ptx, cubin, sass, metallib, assembly, steps, or None for all"


@value
class Debug:
    keep: frozenset[Artifact] | None = frozenset()
    dump_dir: Path = Path()

    def __post_init__(self) -> None:
        if self.keep is not None:
            try:
                object.__setattr__(self, "keep", frozenset(Artifact(value) for value in self.keep))
            except ValueError:
                raise SettingError("debug.keep", str(self.keep), _KEEP_CHOICES) from None
        if not str(self.dump_dir) or "\0" in str(self.dump_dir):
            raise SettingError("debug.dump_dir", str(self.dump_dir), "a nonempty filesystem path")
        object.__setattr__(self, "dump_dir", Path(self.dump_dir))


@node
class Inspection:
    """What a compilation left behind, by kind. A kernel that runs in several launches has one of each launch in
    `phases`, in their order: its own IR is the source kernel's, and its other artifacts are the first launch's."""

    kernel: str
    artifacts: Mapping[Artifact, str | bytes]
    source_suffix: str
    digest: str
    phases: tuple[Self, ...] = ()

    @property
    def ir(self) -> str:
        return self.text(Artifact.IR)

    @property
    def source(self) -> str:
        return self.text(Artifact.SOURCE)

    def save(self, folder: Path) -> list[Path]:
        """Write the kernel and its phases to `folder/<kernel>-<digest>.<extension>` and return the paths."""
        suffixes = {Artifact.SOURCE: self.source_suffix, Artifact.ASSEMBLY: "s"}
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for kind, data in self.artifacts.items():
            paths.append(path := folder / f"{self.kernel}-{self.digest}.{suffixes.get(kind, kind)}")
            path.write_bytes(data.encode() if isinstance(data, str) else data)
        return paths + [path for phase in self.phases for path in phase.save(folder)]

    def text(self, kind: Artifact) -> str:
        """An artifact that is text, such as the PTX."""
        if not isinstance(data := self.artifacts.get(kind), str):
            raise AttributeError(f"{self.kernel} has no text of {kind}; its artifacts are {sorted(self.artifacts)}")
        return data


def from_text(source: str, name: str | None = None) -> ModuleType:
    """Import `source` as a module, so that a kernel held as text is captured as one written in a file is.

    It holds code that a linter or a type checker refuses too, such as a kernel the capture must refuse, written as
    `<name>.py` in a folder that lasts as long as the process. One text gives the same module each time.

    source: the module's text, whose common leading indentation is removed.
    name: the module's name, and its file's in messages; named after the text's digest when omitted.
    """
    text = dedent(source).lstrip("\n")
    name = name or f"text_{sha256(text.encode()).hexdigest()[:12]}"
    if (loaded := sys.modules.get(name)) is not None:
        if _TEXTS.get(name) != text:
            raise ValueError(f"a module named {name!r} is already imported from other source: pass another name")
        return loaded
    (_text_folder() / f"{name}.py").write_text(text)
    invalidate_caches()
    module = import_module(name)
    _TEXTS[name] = text
    return module


@cache
def _text_folder() -> Path:
    """The folder of the modules `from_text` wrote: first on the import path, removed when the process exits."""
    folder = tempfile.TemporaryDirectory(prefix="krn-text-")
    atexit.register(folder.cleanup)
    sys.path.insert(0, folder.name)
    return Path(folder.name)


def capture(kernel: Source, *sample: HostArgument, target: Target | Device | None = None) -> Kernel:
    """The checked IR of a kernel, from its annotations alone or as a launch of the sample arguments would capture it.

    Samples may leave out trailing parameters that have defaults."""
    from ._internals.launch.capture import capture_kernel
    from .compiler.capture import capture
    from .runtime.api import Device as DeviceBase
    from .runtime.api import device

    target = device() if target is None else target
    chosen = target.target if isinstance(target, DeviceBase) else target
    if not sample:
        return capture(inspect.getfile(kernel.fn), kernel.name, target=chosen)
    bound = signature(kernel.fn).bind(*sample)
    bound.apply_defaults()
    return capture_kernel(kernel, tuple(bound.arguments.values()), chosen).kernel


def emit(kernel: Kernel, target: Target, *, launch: Geometry | None = None) -> str:
    """The device text of a captured kernel's first launch, for one item where `launch` names no geometry."""
    from .compiler.artifacts import emit

    return emit(kernel, target, launch=launch)


def inspect_kernel(
    kernel: Kernel,
    target: Target,
    *,
    launch: Geometry | None = None,
    debug: Debug | None = None,
    artifacts: frozenset[Artifact] | None = None,
) -> Inspection:
    """Build the artifacts of a captured kernel, those of `debug.keep` where none are named."""
    from .compiler.artifacts import inspect_kernel

    return inspect_kernel(kernel, target, launch=launch, debug=debug, artifacts=artifacts)
