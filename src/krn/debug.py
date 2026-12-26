import atexit
import faulthandler
import inspect
import json
import linecache
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import weakref
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, field
from enum import StrEnum, auto
from functools import cache
from hashlib import sha256
from importlib import import_module, invalidate_caches
from pathlib import Path
from textwrap import dedent
from types import ModuleType
from typing import TYPE_CHECKING, Self, SupportsIndex, overload

from krn._internals.annotations import signature
from krn._internals.dataclass import node, value
from krn.facts.targets import Target

from ._internals.nv import toolkit
from .errors import SettingError, Span

CALLEE_NOTE = "Capture expands every user callee at its call site; inline decisions apply to emitted helpers only."
SUMMARY = re.compile(r"ERROR SUMMARY: (\d+) error")
INVALID_ACCESS = re.compile(r"^Invalid Metal usage: Invalid (?:load|store) in '(?:device|constant)'", re.MULTILINE)
_TEXTS: dict[str, str] = {}

if TYPE_CHECKING:
    from krn.compiler.capture import ConstValues
    from krn.compiler.dtypes import Dtype, Sketch
    from krn.compiler.ir import Kernel
    from krn.frontend.geometry import Blocks, Geometry
    from krn.runtime.api import Device, HostArgument

    from .compiler.choice import CompilerChoice
    from .frontend.kernel import Kernel as Source
    from .frontend.kernel import KernelMethod, Placed
    from .tracing import TraceEvent

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None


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
class SourceSite:
    """Static operation counts at one Python expression. Unattributed operations share None."""

    span: Span | None
    operations: tuple[tuple[str, int], ...]

    @property
    def expression(self) -> str | None:
        """Read the current source line on demand."""
        if self.span is None:
            return None
        return linecache.getline(self.span.file, self.span.line).strip() or None

    def count(self, name: str | None = None) -> int:
        return sum(n for op, n in self.operations if name is None or op == name)

    def to_json(self) -> dict[str, Json]:
        span = self.span
        return {
            "span": None if span is None else {"file": span.file, "line": span.line, "col": span.col},
            "operations": [[name, n] for name, n in self.operations],
        }


@node
class SourceMap:
    """Operations in the planned IL, before backend lowering and loop execution."""

    sites: tuple[SourceSite, ...]

    @classmethod
    def collect(cls, operations: Iterable[tuple[Span | None, str]]) -> Self:
        counts: defaultdict[Span | None, Counter[str]] = defaultdict(Counter)
        for span, name in operations:
            counts[span][name] += 1
        return cls(tuple(SourceSite(span, tuple(sorted(row.items()))) for span, row in counts.items()))

    def to_json(self) -> dict[str, Json]:
        """Preserve site and operation order in the dataclass wire format."""
        return {"sites": [site.to_json() for site in self.sites]}

    def _totals(self) -> Counter[str]:
        result: Counter[str] = Counter()
        for site in self.sites:
            result.update(dict(site.operations))
        return result

    def count(self, name: str | None = None) -> int:
        """Count all operations or one mnemonic across sites."""
        return sum(site.count(name) for site in self.sites)

    def ranked(self, name: str | None = None) -> tuple[SourceSite, ...]:
        """Largest matching sites first, preserving program order on ties."""
        matches = (site for site in self.sites if site.count(name))
        return tuple(sorted(matches, key=lambda site: site.count(name), reverse=True))

    def diff(self, other: SourceMap) -> dict[str, tuple[int, int]]:
        """Compare totals by mnemonic across builds, even when source lines move."""
        before, after = self._totals(), other._totals()
        return {
            name: (before[name], after[name])
            for name in sorted(before.keys() | after.keys())
            if before[name] != after[name]
        }


@node
class Explanation:
    """The capture roles, launch plan and backend decisions, without executing a kernel."""

    kernel: str
    target: str
    space: tuple[str, ...]
    geometry: dict[str, Json]
    decisions: tuple[tuple[str, str, str], ...]
    variant: str
    helpers: tuple[tuple[str, int, str, str], ...]
    roles: tuple[tuple[str, tuple[str, ...]], ...]
    cap: str | None = None
    callee_note: str = CALLEE_NOTE
    algorithm: str = ""
    cache: str = ""
    basis: str = "compile-time metadata; no kernel ran to produce this"
    steps: tuple[tuple[str, str, str], ...] = ()
    regions: tuple[tuple[str, str, str], ...] = ()
    placement: tuple[tuple[str, str, str], ...] = ()
    signature: tuple[tuple[str, str, str], ...] = ()
    threads: int = 0
    passes: int = 0
    parallelism: tuple[tuple[str, str, str], ...] = ()
    planned: str = ""
    trees: tuple[tuple[str, str, str], ...] = ()
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    source_map: SourceMap | None = None
    build_id: str | None = None
    compiler_choices: tuple[CompilerChoice, ...] = ()
    bodies: tuple[str, ...] = ()
    workspace_bytes: int = 0
    grids: tuple[Blocks, ...] = ()
    shared_bytes: tuple[int | None, ...] = ()

    @classmethod
    def refused(cls, kernel: str, placement: tuple[tuple[str, str, str], ...]) -> Self:
        """The explanation of a launch no device may run: its placement only, since no kernel is captured for it."""
        return cls(
            kernel=kernel,
            target="",
            space=(),
            geometry={},
            decisions=(),
            variant="",
            helpers=(),
            roles=(),
            basis="refused before capture: no kernel plan was made",
            placement=placement,
        )

    @property
    def raises(self) -> tuple[str, ...]:
        """The raise sites the planned kernel keeps, by class and place.

        Each makes every launch bind a fresh error buffer and read it back, a cost on every call even when no lane
        fails."""
        return tuple(
            choice.what.removesuffix(" kept")
            for choice in self.compiler_choices
            if choice.pass_name == "raises" and choice.value == "kept"
        )

    def to_json(self) -> dict[str, Json]:
        return {
            "kernel": self.kernel,
            "bodies": list(self.bodies),
            "workspace_bytes": self.workspace_bytes,
            "target": self.target,
            "space": list(self.space),
            "geometry": self.geometry,
            "grids": [
                {
                    "x": grid.x,
                    "y": grid.y,
                    "z": grid.z,
                    "threads": grid.threads,
                    "cluster": [*grid.cluster] if grid.cluster is not None else None,
                }
                for grid in self.grids
            ],
            "shared_bytes": list(self.shared_bytes),
            "decisions": [list(row) for row in self.decisions],
            "compiler_choices": [choice.to_json() for choice in self.compiler_choices],
            "variant": self.variant,
            "helpers": [list(row) for row in self.helpers],
            "roles": [[name, list(roles)] for name, roles in self.roles],
            "cap": self.cap,
            "callee_note": self.callee_note,
            "algorithm": self.algorithm,
            "cache": self.cache,
            "basis": self.basis,
            "steps": [list(row) for row in self.steps],
            "regions": [list(row) for row in self.regions],
            "placement": [list(row) for row in self.placement],
            "signature": [list(row) for row in self.signature],
            "threads": self.threads,
            "passes": self.passes,
            "parallelism": [list(row) for row in self.parallelism],
            "planned": self.planned,
            "trees": [list(row) for row in self.trees],
            "reads": list(self.reads),
            "writes": list(self.writes),
            "build_id": self.build_id,
            "source_map": self.source_map.to_json() if self.source_map is not None else None,
        }

    def __str__(self) -> str:
        rows = [
            ("kernel", self.kernel, self.target),
            *self.placement,
            *self.signature,
            *(
                (label, ", ".join(names), "")
                for label, names in (("reads", self.reads), ("writes", self.writes))
                if names
            ),
            *([("algorithm", self.algorithm, "")] if self.algorithm else []),
            ("space", "; ".join(self.space), ""),
            ("geometry", str(self.geometry), ""),
            *self.parallelism,
            *self.decisions,
            *self.steps,
            *self.regions,
            ("variant", self.variant, ""),
            ("cache", self.cache, ""),
            ("basis", self.basis, ""),
        ]
        rows.extend((f"helper {name} ({size})", qualifier, why) for name, size, qualifier, why in self.helpers)
        rows.extend(
            ("roles " + name, ", ".join(roles), self.callee_note if "callee" in roles else "")
            for name, roles in self.roles
        )
        if self.cap:
            rows.append(("cooperative cap", self.cap, ""))
        width = max(len(name) for name, _, _ in rows)
        table = "\n".join(f"{name:<{width}}  {value}  {why}".rstrip() for name, value, why in rows)
        return f"{table}\n\nplanned IL\n{self.planned}" if self.planned else table


_KEEP_CHOICES = "ir, source, ptx, cubin, sass, metallib, assembly, steps, or None for all"


@value
class Debug:
    keep: frozenset[Artifact] | None = field(default=frozenset(), metadata={"vendors": ("nv", "amd", "apple", "cpu")})
    dump_dir: Path = field(default=Path(), metadata={"vendors": ("nv", "amd", "apple", "cpu")})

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
    """Artifacts selected by `Debug.keep`. A split kernel exposes its launches in execution order through
    `phases`. Its top-level IR describes the source kernel and its backend artifacts describe the first launch.
    Each phase has its own legal IL and backend artifacts."""

    kernel: str
    artifacts: Mapping[Artifact, str | bytes]
    source_suffix: str
    digest: str
    phases: tuple[Inspection, ...] = ()
    source_map: SourceMap | None = None
    build_id: str | None = None
    compiler_choices: tuple[CompilerChoice, ...] = ()

    @property
    def ir(self) -> str:
        return self._text(Artifact.IR)

    @property
    def source(self) -> str:
        return self._text(Artifact.SOURCE)

    @property
    def ptx(self) -> str:
        return self._text(Artifact.PTX)

    @property
    def cubin(self) -> bytes:
        return self._bytes(Artifact.CUBIN)

    @property
    def sass(self) -> str:
        return self._text(Artifact.SASS)

    def _text(self, kind: Artifact) -> str:
        data = self._get(kind)
        if isinstance(data, bytes):
            raise TypeError(f"{kind} is binary: read it as bytes")
        return data

    def _bytes(self, kind: Artifact) -> bytes:
        data = self._get(kind)
        if not isinstance(data, bytes):
            raise TypeError(f"{kind} is text: read it as str")
        return data

    def _get(self, kind: Artifact) -> str | bytes:
        try:
            return self.artifacts[kind]
        except KeyError:
            raise AttributeError(f"{self.kernel} has no {kind}; the artifacts are {sorted(self.artifacts)}") from None

    def save(self, folder: Path) -> list[Path]:
        """Write the kernel and its phases to `folder/<kernel>-<digest>.<extension>` and return the paths."""
        suffix = {
            Artifact.IR: "ir",
            Artifact.SOURCE: self.source_suffix,
            Artifact.PTX: "ptx",
            Artifact.CUBIN: "cubin",
            Artifact.SASS: "sass",
            Artifact.METALLIB: "metallib",
            Artifact.ASSEMBLY: "s",
        }
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / f"{self.kernel}-{self.digest}.{suffix[kind]}" for kind in self.artifacts]
        for path, data in zip(paths, self.artifacts.values(), strict=True):
            if isinstance(data, bytes):
                path.write_bytes(data)
            else:
                path.write_text(data)
        for phase in self.phases:
            paths.extend(phase.save(folder))
        return paths


class Described:
    """An object a snapshot can describe. Streams, devices and queues override `describe`."""

    def describe(self) -> dict[str, Json]:
        return {"type": type(self).__name__}


_watched: weakref.WeakSet[Described] = weakref.WeakSet()


def watch[D: Described](obj: D) -> D:
    """Make `obj` appear in snapshots for as long as it lives. Runtimes call this in their constructors."""
    _watched.add(obj)
    return obj


class _History[T](deque[T]):
    """Support the same explicit slices as an unbounded trace."""

    @overload
    def __getitem__(self, key: SupportsIndex, /) -> T: ...

    @overload
    def __getitem__(self, key: slice, /) -> list[T]: ...

    def __getitem__(self, key: SupportsIndex | slice, /) -> T | list[T]:
        if isinstance(key, slice):
            return list(self)[key]
        return super().__getitem__(key)


class Recorder(Described):
    """Keep the latest matching trace events and expose summaries to live debuggers."""

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        """Read a stable window in callback order, oldest first."""
        return tuple(self._events.copy())

    def __call__(self, event: TraceEvent) -> None:
        self._events.append(event)

    def __init__(self, name: str, *, limit: int = 32) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("expected a nonempty recorder name")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("expected a positive event limit")
        self.name = name
        self._events: _History[TraceEvent] = _History(maxlen=limit)
        watch(self)

    @staticmethod
    def _event_summary(event: TraceEvent) -> dict[str, Json]:
        """Report dispatch evidence without source text, arguments or exception messages."""
        owner = event.invocation
        decision = event.decision or (owner.decision if owner else None)
        details: dict[str, Json] = {
            "kind": event.kind,
            "name": event.name,
            "target": event.target,
            "outcome": event.outcome,
            "route": event.route,
            "host_ns": event.host_ns,
            "path": [[name, number] for name, number in event.path],
            "invocation_id": event.invocation_id,
            "schedule_id": event.schedule_id,
        }
        if event.binding is not None:
            details["binding"] = event.binding
        if event.rebound is not None:
            details["rebound"] = list(event.rebound)
        if decision is not None:
            details["operation"] = decision.operation
            details["implementation"] = decision.implementation
            details["failed_checks"] = [key for key, limit in decision.constraints().items() if not limit.passed]
        return details

    def describe(self) -> dict[str, Json]:
        """Summarize a copy so a concurrent append cannot interrupt formatting."""
        return {
            "type": "Recorder",
            "name": self.name,
            "limit": self._events.maxlen,
            "events": [self._event_summary(event) for event in self.events],
        }

    @contextmanager
    def trace(
        self,
        label: str | None = None,
        *,
        where: Callable[[TraceEvent], bool] | None = None,
        break_when: Callable[[TraceEvent], bool] | None = None,
        specializations: bool = False,
        stack_limit: int = 1,
    ) -> Generator[Self]:
        """Stream one scope into this window without retaining a second history."""
        from .tracing import Trace

        with Trace(
            label=label,
            where=where,
            break_when=break_when,
            specializations=specializations,
            stack_limit=stack_limit,
            recorder=self,
        ):
            yield self


@node
class Snapshot:
    """The state of a process that explains a hang or a wrong answer, and the JSON it travels as."""

    time: float
    pid: int
    python: str
    free_threaded: bool
    argv: list[str]
    environment: dict[str, str]
    objects: list[dict[str, Json]]
    threads: dict[str, list[str]]
    settings: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls(**json.loads(text))


def snapshot() -> Snapshot:
    """The state of this process: interpreter, watched objects, thread stacks."""
    from .runtime.settings import current_settings

    return Snapshot(
        time=time.time(),
        pid=os.getpid(),
        python=sys.version.split()[0],
        free_threaded=not sys._is_gil_enabled(),
        argv=[*sys.argv],
        environment={},
        settings=current_settings().key,
        objects=[obj.describe() for obj in list(_watched)],
        threads={str(ident): [*traceback.format_stack(frame)] for ident, frame in sys._current_frames().items()},
    )


_SCRIPT = """
import os, sys, traceback
try:
    from krn.debug import Snapshot, snapshot
    text = snapshot().to_json()
except ImportError as error:
    import json, time
    text = json.dumps({{
        "time": time.time(), "pid": os.getpid(), "python": sys.version.split()[0],
        "free_threaded": not sys._is_gil_enabled(), "argv": list(sys.argv), "environment": {{}},
        "objects": [{{"type": "krn is not importable in the target", "error": str(error)}}],
        "threads": {{str(i): traceback.format_stack(f) for i, f in sys._current_frames().items()}},
    }})
with open({part!r}, "w") as out:
    out.write(text)
os.replace({part!r}, {result!r})
"""


def attach(pid: int, *, timeout: float = 10.0) -> Snapshot:
    """Run `snapshot()` inside the Python process `pid` and return what it found."""
    with tempfile.TemporaryDirectory(prefix="krn-attach-") as folder:
        script, result = Path(folder, "snapshot.py"), Path(folder, "snapshot.json")
        script.write_text(_SCRIPT.format(part=str(result) + ".part", result=str(result)))
        sys.remote_exec(pid, str(script))
        deadline = time.monotonic() + timeout
        while not result.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"process {pid} did not reach a safe point in {timeout}s; it may be blocked in a native call: "
                    f"send SIGUSR1 to a process that called debug.install() to dump its thread stacks"
                )
            time.sleep(0.005)
        return Snapshot.from_json(result.read_text())


def install(stacks: Path | None = None) -> None:
    """Dump every thread's stack on SIGUSR1, from the C level, so it works while the interpreter is blocked."""
    faulthandler.register(signal.SIGUSR1, file=stacks.open("a") if stacks else sys.stderr, all_threads=True)


@node
class Location:
    """A place in the Python source of a kernel: the file and line a breakpoint or a report names."""

    file: str
    line: int

    def __str__(self) -> str:
        return f"{self.file}:{self.line}"


def pending(breakpoints: Sequence[Location]) -> list[str]:
    """The kernel's module loads after the debugger starts, so a Python-line breakpoint must be allowed to wait for
    it."""
    return ["set breakpoint pending on"] if breakpoints else []


class Debugger(ABC):
    """A tool that wraps the interpreter. `argv` builds the command; running it is the caller's choice."""

    def environment(self) -> Mapping[str, str]:
        """Variables the tool needs set in the child process."""
        return {}

    @abstractmethod
    def argv(self, script: Path, *args: str) -> tuple[str, ...]:
        """The command line that runs `python script args` under the tool."""


@node
class CUDAGdb(Debugger):
    """`cuda-gdb` on the interpreter. `batch` runs the commands and exits, so an agent can read the transcript.
    `break_on_launch` also stops at the first line of every kernel, before the breakpoints, so it is off by default."""

    breakpoints: Sequence[Location] = ()
    commands: Sequence[str] = ()
    break_on_launch: bool = False
    batch: bool = False

    def argv(self, script: Path, *args: str) -> tuple[str, ...]:
        prelude = ["set cuda break_on_launch application"] if self.break_on_launch else []
        steps = [
            *prelude,
            *pending(self.breakpoints),
            *(f"break {where}" for where in self.breakpoints),
            "run",
            *self.commands,
        ]
        flags = [item for step in steps for item in ("-ex", step)]
        return (
            "cuda-gdb",
            *(("-batch",) if self.batch else ()),
            *flags,
            "--args",
            sys.executable,
            str(script),
            *args,
        )


class Sanitizer(StrEnum):
    MEMCHECK = auto()
    RACECHECK = auto()
    SYNCCHECK = auto()
    INITCHECK = auto()


@node
class SanitizerReport:
    """What one launch rerun under a sanitizer reported: the child's exit code, the number of errors the tool counted
    and the whole text the child wrote."""

    exit_code: int
    errors: int
    text: str


class SanitizerTool(Debugger):
    """A tool that reruns a launch in a child process and counts the errors in its report."""

    @abstractmethod
    def errors(self, text: str) -> int:
        """The number of errors the tool's report `text` names."""

    def run(self, script: Path, *args: str) -> SanitizerReport:
        """Run `python script args` under the tool in a child process, and read the report it writes."""
        done = subprocess.run(
            self.argv(script, *args),
            env={**os.environ, **self.environment()},
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        text = done.stdout + done.stderr
        return SanitizerReport(exit_code=done.returncode, errors=self.errors(text), text=text)


@node
class ComputeSanitizer(SanitizerTool):
    tool: Sanitizer = Sanitizer.MEMCHECK

    def argv(self, script: Path, *args: str) -> tuple[str, ...]:
        tool = toolkit.require("compute-sanitizer")
        return (str(tool), "--tool", self.tool.value, sys.executable, str(script), *args)

    def errors(self, text: str) -> int:
        if (match := SUMMARY.search(text)) is None:
            raise RuntimeError(f"{self.tool} printed no ERROR SUMMARY line, so its report cannot be counted:\n{text}")
        return int(match.group(1))


@node
class ShaderValidation(SanitizerTool):
    """Metal's shader validation layer, the sanitizer of an Apple GPU."""

    def argv(self, script: Path, *args: str) -> tuple[str, ...]:
        return (sys.executable, str(script), *args)

    def environment(self) -> Mapping[str, str]:
        return {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}

    def errors(self, text: str) -> int:
        return len(INVALID_ACCESS.findall(text))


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


def capture[R](
    kernel: Source[..., R] | KernelMethod[R] | Placed[..., R],
    *sample: HostArgument,
    consts: ConstValues | None = None,
    dtypes: Mapping[str, Dtype | Sketch] | None = None,
    ranks: Mapping[str, int] | None = None,
    target: Target | Device | None = None,
) -> Kernel:
    """Capture IR for a target. Sample arguments may omit trailing parameters with defaults."""
    from krn._internals.launch.capture import capture_kernel
    from krn.compiler import api
    from krn.runtime.api import Device as DeviceBase
    from krn.runtime.api import device

    match target:
        case None:
            chosen = device().target
        case DeviceBase():
            chosen = target.target
        case _:
            chosen = target
    source, prefix, sizes = _declaration(kernel)
    if not sample and not prefix:
        return api.capture(
            inspect.getfile(source.fn),
            source.name,
            values=sizes or None,
            consts=consts,
            dtypes=dtypes,
            ranks=ranks,
            target=chosen,
        )
    if consts or dtypes or ranks:
        raise TypeError(
            f"capture({source.name}) binds its types from the sample arguments: pass the samples, or dtypes= and "
            "ranks=, not both"
        )
    values = _samples(source.name, signature(kernel), sizes, sample)
    return capture_kernel(source, (*prefix, *values), chosen).kernel


def _declaration[R](
    kernel: Source[..., R] | KernelMethod[R] | Placed[..., R],
) -> tuple[Source[..., R], tuple[HostArgument, ...], Mapping[str, int]]:
    """Separate a declaration from its bound receiver and bracketed integers."""
    from .frontend.kernel import KernelMethod, Placed

    if isinstance(kernel, KernelMethod):
        return kernel.__func__, (kernel.__self__,), kernel.sizes
    if isinstance(kernel, Placed):
        return kernel.kernel, (), kernel.kept_sizes() if kernel.sizes else {}
    return kernel, (), {}


def _samples(
    name: str, declared: inspect.Signature, sizes: Mapping[str, int], sample: tuple[HostArgument, ...]
) -> tuple[HostArgument, ...]:
    """Bind samples in declaration order and honor optional trailing parameters."""
    parameters = declared.parameters
    if len(sample) > len(parameters):
        raise TypeError(f"capture({name}) accepts at most {len(parameters)} samples, got {len(sample)}")
    if sizes.keys() & set(tuple(parameters)[: len(sample)]):
        raise TypeError(f"capture({name}) received a bracketed size twice")
    trailing = tuple(parameters.values())[len(sample) :]
    if missing := [p.name for p in trailing if p.default is inspect.Parameter.empty]:
        raise TypeError(f"capture({name}) needs samples for {', '.join(missing)}")
    return (*sample, *(param.default for param in trailing))


def emit(kernel: Kernel, target: Target, *, launch: Geometry | None = None) -> str:
    """Emit the first launch module. For every module of a split kernel use `inspect_kernel(...).phases`.
    The default geometry is a single item.
    For a two-block cluster, pass `launch=Blocks(2, threads=128, cluster=(2, 1, 1))`."""
    from krn.compiler import api

    return api.emit(kernel, target, launch=launch)


def inspect_kernel(
    kernel: Kernel,
    target: Target,
    *,
    launch: Geometry | None = None,
    debug: Debug | None = None,
    artifacts: frozenset[Artifact] | None = None,
) -> Inspection:
    """Build the requested artifacts with the same geometry as `emit`. The default selection comes from `debug.keep`."""
    from krn.compiler import api

    return api.inspect_kernel(kernel, target, launch=launch, debug=debug, artifacts=artifacts)
