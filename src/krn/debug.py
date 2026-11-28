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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, field
from enum import StrEnum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Self

from krn._internals.annotations import signature
from krn._internals.cuda import toolkit
from krn._internals.dataclass import node, value
from krn._internals.records.attributes import LAUNCH, RAISED
from krn.errors import SettingError
from krn.facts.targets import Target

if TYPE_CHECKING:
    from krn.compiler.capture import ConstValues
    from krn.compiler.dtypes import Dtype, Sketch
    from krn.compiler.ir import Kernel
    from krn.errors import LaunchOrigin
    from krn.exceptions.host import Raised
    from krn.frontend.kernel import Kernel as Source
    from krn.runtime.api import Device, HostArgument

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


CALLEE_NOTE = "Capture expands every user callee at its call site; inline decisions apply to emitted helpers only."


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
    path: str = ""
    refusal: str = ""
    planned: str = ""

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

    def to_json(self) -> dict[str, Json]:
        return {
            "kernel": self.kernel,
            "target": self.target,
            "space": list(self.space),
            "geometry": self.geometry,
            "decisions": [list(row) for row in self.decisions],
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
            "path": self.path,
            "refusal": self.refusal,
            "planned": self.planned,
        }

    def __str__(self) -> str:
        rows = [
            ("kernel", self.kernel, self.target),
            *self.placement,
            *self.signature,
            *([("algorithm", self.algorithm, "")] if self.algorithm else []),
            ("space", "; ".join(self.space), ""),
            ("geometry", str(self.geometry), ""),
            *self.parallelism,
            *self.decisions,
            *self.steps,
            *self.regions,
            ("variant", self.variant, ""),
            *([("path", self.path, self.refusal)] if self.path else []),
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


_KEEP_CHOICES = "ir, source, ptx, cubin, sass, metallib, or all"


@value
class Debug:
    keep: frozenset[Artifact] | None = field(default=frozenset(), metadata={"vendors": ("nv", "amd", "apple", "cpu")})
    dump_dir: Path = field(default=Path(), metadata={"vendors": ("nv", "amd", "apple", "cpu")})
    diagnostics: frozenset[str] = field(default=frozenset(), metadata={"vendors": ("nv", "amd", "apple", "cpu")})
    decisions: bool = field(default=False, metadata={"vendors": ("nv", "amd", "apple", "cpu")})

    def __post_init__(self) -> None:
        if not isinstance(self.decisions, bool):
            raise SettingError("debug.decisions", str(self.decisions), "a boolean")
        if self.keep is not None:
            try:
                object.__setattr__(self, "keep", frozenset(Artifact(value) for value in self.keep))
            except ValueError:
                raise SettingError("debug.keep", str(self.keep), _KEEP_CHOICES) from None
        diagnostics = frozenset(self.diagnostics)
        if diagnostics - {"warnings", "remarks", "remarks{ptxas}", "1", "decisions"}:
            raise SettingError("debug.diagnostics", str(diagnostics), "warnings,remarks,remarks{ptxas},1 or decisions")
        object.__setattr__(self, "diagnostics", diagnostics)
        object.__setattr__(self, "dump_dir", Path(self.dump_dir))
        object.__setattr__(self, "decisions", self.decisions or bool({"1", "decisions"} & diagnostics))

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> Self:
        env = os.environ if environ is None else environ
        keep = env.get("KRN_DEBUG_KEEP", "")
        try:
            artifacts = None if keep == "all" else frozenset(Artifact(name) for name in keep.split(",") if name)
        except ValueError:
            raise SettingError("KRN_DEBUG_KEEP", keep, _KEEP_CHOICES) from None
        diagnostics = frozenset(part for part in env.get("KRN_DEBUG_DIAG", "").split(",") if part)
        if diagnostics - {"warnings", "remarks", "remarks{ptxas}", "1", "decisions"}:
            raise SettingError(
                "KRN_DEBUG_DIAG", env["KRN_DEBUG_DIAG"], "warnings,remarks,remarks{ptxas},1 or decisions"
            )
        dump = env.get("KRN_DEBUG_DUMP_DIR", ".")
        if not dump or "\0" in dump:
            raise SettingError("KRN_DEBUG_DUMP_DIR", dump, "a nonempty filesystem path")
        return cls(
            keep=artifacts,
            dump_dir=Path(dump),
            diagnostics=diagnostics,
            decisions=bool({"1", "decisions"} & diagnostics),
        )


@node
class Inspection:
    """The artifacts of one compiled kernel. A missing one is absent, not empty: `KRN_DEBUG_KEEP` says what to build."""

    kernel: str
    artifacts: Mapping[Artifact, str | bytes]
    source_suffix: str
    digest: str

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
        """Write every artifact to `folder/<kernel>-<digest>.<extension>` and return the paths; the SOURCE text takes
        the backend's `source_suffix`."""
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

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls(**json.loads(text))


def snapshot() -> Snapshot:
    """The state of this process: interpreter, watched objects, thread stacks."""
    return Snapshot(
        time=time.time(),
        pid=os.getpid(),
        python=sys.version.split()[0],
        free_threaded=not sys._is_gil_enabled(),
        argv=[*sys.argv],
        environment={key: value for key, value in os.environ.items() if key.startswith("KRN_")},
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
    """Run `snapshot()` inside the Python process `pid` and return what it found.

    Needs the OS permission that a native debugger needs (ptrace), an interpreter of the same version and the same
    build kind (free-threaded or not) as this one, and a target that reaches a safe evaluation point in `timeout`
    seconds; a process stuck in a native call does not, and the `TimeoutError` says to use `install()`'s signal.
    """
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
    """The kernel's module loads after the debugger starts, so a Python-line breakpoint must be allowed to wait for it.

    Without this a batch session answers the debugger's question "make breakpoint pending?" with no and sets nothing.
    """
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


SUMMARY = re.compile(r"ERROR SUMMARY: (\d+) error")
INVALID_ACCESS = re.compile(r"^Invalid Metal usage: Invalid (?:load|store) in '(?:device|constant)'", re.MULTILINE)


@node
class SanitizerReport:
    """What one launch rerun under a sanitizer reported: the child's exit code, the number of errors the tool counted
    and the whole text the child wrote. Metal's validation layer names the kind of access, the address space, the byte
    offset, the kernel, and the length and GPU address of the buffer. It names no thread, block, access size or source
    line, so the report carries none of them, and the text keeps everything Metal wrote."""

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
    """Metal's shader validation layer, the sanitizer of an Apple GPU. The layer checks each access a shader makes to a
    device or constant buffer against the buffer's length, and with the report-to-stderr variable it writes every
    invalid access as an `Invalid Metal usage` line. The variables must be set before the process creates its Metal
    device, which the child process does, since it starts with them."""

    def argv(self, script: Path, *args: str) -> tuple[str, ...]:
        return (sys.executable, str(script), *args)

    def environment(self) -> Mapping[str, str]:
        return {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}

    def errors(self, text: str) -> int:
        return len(INVALID_ACCESS.findall(text))


@node
class Failure:
    """A kernel failure read back to its source: the raise and its line, the logical item, the lane and the launch.

    expression is the source line of the raise, None when its file cannot be read. launch is None when no launch
    delivered the failure, and otherwise names the launch line and the target's name.
    """

    kernel: str
    file: str
    line: int
    column: int
    expression: str | None
    item: int | None
    block: int
    thread: int
    launch: LaunchOrigin | None

    def typed_ir(
        self,
        target: Target,
        *,
        consts: ConstValues | None = None,
        dtypes: Mapping[str, Dtype | Sketch] | None = None,
    ) -> str:
        """The typed IR of the kernel as capture gives it for `target`, re-captured from its file, `(line N)` marked.

        target is the one the kernel ran on: launch.target names only the family. consts and dtypes are the ones the
        launch used, when the kernel takes them.
        """
        from krn.compiler import api
        from krn.compiler.artifacts import format_ir

        kernel = api.capture(self.file, self.kernel, consts=consts, dtypes=dtypes, target=target)
        return format_ir(kernel.body)


def locate(error: BaseException) -> Failure:
    """The source of a kernel failure: its raise, its logical item, its lane and the launch that ran it.

    error is a failure a launch delivered, or one member of its KernelErrorGroup. Any other exception is a TypeError,
    because no kernel raised it.
    """
    try:
        raised: Raised = getattr(error, RAISED)
    except AttributeError:
        raise TypeError(
            f"{type(error).__name__} was not raised by a kernel launch, so it has no kernel source"
        ) from None
    site = raised.site
    return Failure(
        kernel=site.kernel,
        file=site.file,
        line=site.line,
        column=site.column,
        expression=linecache.getline(site.file, site.line).strip() or None,
        item=raised.item,
        block=raised.block,
        thread=raised.thread,
        launch=getattr(error, LAUNCH, None),
    )


def capture[R](
    kernel: Source[..., R],
    *sample: HostArgument,
    consts: ConstValues | None = None,
    dtypes: Mapping[str, Dtype | Sketch] | None = None,
    ranks: Mapping[str, int] | None = None,
    target: Target | Device | None = None,
) -> Kernel:
    """The IR of `kernel` for `target`: a device stands for its target, and None takes the device launches use. The
    file and the name come from the kernel itself. It is the IR a launch lowers and `explain` describes, with each
    elementwise binding folded into its reader.

    sample: one argument per parameter, as a launch takes them, whose type and rank bind an unannotated kernel exactly
        as the launch binds it. Without samples, `dtypes` gives each array parameter's element type and `ranks` its
        rank, by parameter name.
    """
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
    if not sample:
        return api.capture(
            inspect.getfile(kernel.fn), kernel.name, consts=consts, dtypes=dtypes, ranks=ranks, target=chosen
        )
    if consts or dtypes or ranks:
        raise TypeError(
            f"capture({kernel.name}) binds its types from the sample arguments: pass the samples, or dtypes= and "
            "ranks=, not both"
        )
    names = tuple(signature(kernel.fn).parameters)
    if len(sample) != len(names):
        raise TypeError(
            f"capture({kernel.name}) needs one sample argument for each of its {len(names)} parameters "
            f"({', '.join(names)}), not {len(sample)}"
        )
    return capture_kernel(kernel, sample, chosen).kernel


def emit(kernel: Kernel, target: Target) -> str:
    """The text the backend a launch of `target` runs on lowers `kernel` to, once that backend admits it. A launch
    refuses a target its configured backend does not admit; this text does not."""
    from krn.compiler import api

    return api.emit(kernel, target)


def inspect_kernel(
    kernel: Kernel,
    target: Target,
    *,
    debug: Debug | None = None,
    artifacts: frozenset[Artifact] | None = None,
) -> Inspection:
    """The artifacts of `kernel` for `target`, built by the backend `emit` names for `target`: the ones `debug.keep`
    names, unless `artifacts` is given. An artifact that backend does not make is refused by name."""
    from krn.compiler import api

    return api.inspect_kernel(kernel, target, debug=debug, artifacts=artifacts)
