"""Frozen settings snapshots, seeded at import and changed through krn.configure.

Only KRN_TARGET, KRN_CACHE_DIR and the KRN_DEBUG_ group seed settings.
Code arguments take precedence over scoped settings, process settings, seeds and defaults.
"""

import math
import os
import sys
from annotationlib import ForwardRef
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import field, fields, is_dataclass, replace
from enum import StrEnum, auto
from functools import cached_property, wraps
from pathlib import Path
from threading import RLock
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Literal, Self, get_args, get_origin

from .._internals.annotations import evaluated, hints
from .._internals.dataclass import value
from ..backends import Backend, resolve
from ..compiler.contract import Invariance, Reproducibility
from ..debug import Debug
from ..errors import SettingError as SettingError
from ..errors import TargetError
from ..facts.portability import Portable
from ..facts.targets import Target
from ..frontend.options import Mode as Mode
from ..frontend.records import Const
from .compile_options import Opt

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

VENDORS = ("nv", "amd", "apple", "cpu", "intel")  # the vendors a setting applies to, by their target key
SUPPORTED = {"vendors": VENDORS}
_DEVICE_NAMES = {"apple": "Metal", "intel": "Intel"}  # a vendor without device printf names itself in the refusal


class Policy(StrEnum):
    """How a precision ladder trades decode work for bytes moved."""

    COMPUTE_BOUND = auto()
    MEMORY_BOUND = auto()


def _positive(name: str, value: int | None) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise SettingError(name, str(value), "a positive integer")


@value
class Run:
    target: str | None = field(default=None, metadata=SUPPORTED)
    graphs: bool = field(default=True, metadata=SUPPORTED)
    drain_seconds: float = field(default=60.0, metadata=SUPPORTED)  # the longest `krn.asyncio.drain` waits by default
    variants: Mapping[str, str] = field(default_factory=dict, metadata=SUPPORTED)
    config: Mapping[str, str] = field(default_factory=dict, metadata=SUPPORTED)
    device: int | str | None = field(default=None, metadata=SUPPORTED)  # a device alias or a device token

    def __post_init__(self) -> None:
        if isinstance(self.device, str) and self.device:
            object.__setattr__(self, "device", str(self.device))
        elif self.device is not None and not (type(self.device) is int and self.device >= 0):
            raise SettingError("run.device", str(self.device), "a device alias (0 or more) or a device token")
        if (
            isinstance(self.drain_seconds, bool)
            or not isinstance(self.drain_seconds, int | float)
            or self.drain_seconds <= 0
        ):
            raise SettingError("run.drain_seconds", str(self.drain_seconds), "a positive number of seconds")
        if self.target is not None:
            try:
                Target.of(self.target)
            except ValueError, KeyError:
                raise SettingError("run.target", self.target, "a known target architecture") from None
        if not isinstance(self.graphs, bool):
            raise SettingError("run.graphs", str(self.graphs), "a boolean")
        for key, item in self.config.items():
            kernel, dot, name = key.partition(".")
            if not kernel or not dot or not name or "." in name:
                raise SettingError("run.config", f"{key}={item}", "kernel.field=value pairs")
        object.__setattr__(self, "variants", MappingProxyType(dict(self.variants)))
        object.__setattr__(self, "config", MappingProxyType(dict(self.config)))


@value
class Cache:
    dir: Path | None = field(
        default=None,
        metadata={
            "vendors": ("nv", "amd", "apple", "cpu"),
            "reasons": {
                "intel": "the Intel driver keeps its own compiler cache, which krn does not serialize",
            },
            "instead": "leave cache.dir unset",
        },
    )
    disk: bool = field(default=True, metadata=SUPPORTED)
    disk_bytes: int | None = field(default=None, metadata=SUPPORTED)  # the bytes each store on disk keeps
    device_bytes: int | None = field(default=None, metadata=SUPPORTED)  # the bytes of tables kept on each device

    def __post_init__(self) -> None:
        if self.dir is not None:
            object.__setattr__(self, "dir", Path(self.dir))
        if not isinstance(self.disk, bool):
            raise SettingError("cache.disk", str(self.disk), "a boolean")
        _positive("cache.disk_bytes", self.disk_bytes)
        _positive("cache.device_bytes", self.device_bytes)

    @property
    def kept(self) -> Path | None:
        """The directory compiled programs are kept in between processes, None with `cache.disk=False`."""
        return self.path if self.disk else None

    @property
    def path(self) -> Path:
        """The cache directory: `cache.dir` (which `KRN_CACHE_DIR` seeds), else `~/.cache/krn`."""
        return self.dir or Path.home() / ".cache" / "krn"


@value
class Precision:
    floor_bits: int | None = field(default=None, metadata=SUPPORTED)
    policy: Policy | None = field(default=None, metadata=SUPPORTED)
    pins: Mapping[str, str] = field(default_factory=dict, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        _positive("precision.floor_bits", self.floor_bits)
        if self.policy is not None:
            object.__setattr__(self, "policy", Policy(self.policy))
        object.__setattr__(self, "pins", MappingProxyType(dict(self.pins)))


LIB_MODES = frozenset(
    (
        "auto",
        "ours",
        "vendor",
        "cublas",
        "cublaslt",
        "cusparse",
        "hipblaslt",
        "mps",
        "mkl",
        "onednn",
    )
)


@value
class Lib:
    mode: str = field(default="auto", metadata=SUPPORTED)
    matmul: str | None = field(default=None, metadata=SUPPORTED)
    cholesky: str | None = field(default=None, metadata=SUPPORTED)
    solve_triangular: str | None = field(default=None, metadata=SUPPORTED)
    fft: str | None = field(default=None, metadata=SUPPORTED)
    spmv: str | None = field(default=None, metadata=SUPPORTED)
    spmm: str | None = field(default=None, metadata=SUPPORTED)
    tune: str = field(default="lazy", metadata=SUPPORTED)

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            allowed = {"off", "lazy", "eager"} if item.name == "tune" else LIB_MODES
            if value is not None and value not in allowed:
                raise SettingError(f"lib.{item.name}", value, "|".join(sorted(allowed)))


@value
class BackendCompile:
    std: str | None = field(default=None, metadata={"vendors": ("nv", "amd")})
    opt: Opt | None = field(default=None, metadata=SUPPORTED)
    march: str | None = field(default=None, metadata={"vendors": ("nv", "amd", "cpu")})

    def __post_init__(self) -> None:
        if self.opt is not None:
            try:
                object.__setattr__(self, "opt", Opt(self.opt))
            except ValueError:
                accepted = ", ".join(level.value for level in Opt)
                raise SettingError("compile.<vendor>.opt", str(self.opt), f"one of {accepted}") from None


@value
class Compile:
    cuda: BackendCompile = field(default_factory=BackendCompile, metadata=SUPPORTED)
    amd: BackendCompile = field(default_factory=BackendCompile, metadata=SUPPORTED)
    metal: BackendCompile = field(default_factory=BackendCompile, metadata=SUPPORTED)
    cpu: BackendCompile = field(default_factory=BackendCompile, metadata=SUPPORTED)
    intel: BackendCompile = field(default_factory=BackendCompile, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        """No AMD or Intel backend exists, so no setting of either has a toolchain to reach: each one set is refused by
        name."""
        for vendor, group, backend in (("amd", self.amd, "AMD"), ("intel", self.intel, "Intel")):
            for item in fields(group):
                if (value := getattr(group, item.name)) is not None:
                    raise SettingError(
                        f"compile.{vendor}.{item.name}",
                        str(value),
                        f"an unset value, since krn has no {backend} backend",
                    )


@value
class Warn:
    """Conservative warning budgets: half typical GPU resources, any spill, and whole warps.

    Registers above 128, occupancy below 25%, any spilled bytes, fewer than 64 threads,
    or more than 256 expanded instructions merit inspection. Checks require backend facts.

    `warn_software_fallback` reports a general function (`krn.math.saturating_add` and its kin) that a GPU runs as a
    software sequence rather than one native instruction, and a conversion of a narrow float (fp8, fp6, fp4) that a GPU
    composes in software. A conversion's kind is spelled `software-fallback:<from>-to-<to>`, such as
    `software-fallback:f8e4m3fn-to-f32`. `software_fallback_min_instructions` is the shortest such sequence that warns:
    the default of 3 lets a one- or two-operation sequence pass silently. The CPU backend never warns.

    `warn_strict_atomic_cas` reports a float32 atomic add or subtract on a GPU that runs as a compare-and-swap loop,
    because the native instruction would flush subnormals to zero.

    `warn_denormal_flush` reports a strict float32 operation that a target flushes (`denormal_flushes` in
    `facts.targets`): the device run then differs from an exact run for subnormal inputs. It warns once per kernel,
    operation and target, and the CPU and NVIDIA targets never warn.
    """

    max_registers_per_thread: int = field(default=128, metadata=SUPPORTED)
    min_occupancy: float = field(default=0.25, metadata=SUPPORTED)
    max_spilled_bytes: int = field(default=0, metadata=SUPPORTED)
    min_threads_per_block: int = field(default=64, metadata=SUPPORTED)
    max_unrolled_instructions: int = field(default=256, metadata=SUPPORTED)
    warn_on_unproven_aliasing: bool = field(default=True, metadata=SUPPORTED)
    warn_on_unfilled_warps: bool = field(default=True, metadata=SUPPORTED)
    warn_software_fallback: bool = field(default=True, metadata=SUPPORTED)
    software_fallback_min_instructions: int = field(default=3, metadata=SUPPORTED)
    warn_strict_atomic_cas: bool = field(default=True, metadata=SUPPORTED)
    warn_denormal_flush: bool = field(default=True, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        for name in (
            "max_registers_per_thread",
            "max_spilled_bytes",
            "min_threads_per_block",
            "max_unrolled_instructions",
            "software_fallback_min_instructions",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SettingError(f"warn.{name}", str(value), "a nonnegative integer")
        if not math.isfinite(self.min_occupancy) or not 0 <= self.min_occupancy <= 1:
            raise SettingError("warn.min_occupancy", str(self.min_occupancy), "a fraction from 0 to 1")
        for name in (
            "warn_on_unproven_aliasing",
            "warn_on_unfilled_warps",
            "warn_software_fallback",
            "warn_strict_atomic_cas",
            "warn_denormal_flush",
        ):
            if not isinstance(getattr(self, name), bool):
                raise SettingError(f"warn.{name}", str(getattr(self, name)), "a boolean")


MAX_CAPACITY = 1 << 16  # failure records one launch may retain
MAX_SLOTS = 64  # scalar words one failure record may carry


def _bounded(name: str, value: int, limit: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= limit:
        raise SettingError(name, str(value), f"a positive integer no larger than {limit}")


@value
class Errors:
    """What a kernel's uncaught failures record, and how many of them the host gets back.

    capacity: the failure records a launch retains. slots: the scalar words per record, which bound the payload of each
    exception. The device counts every uncaught lane failure even when no record fits, so a launch reports how many it
    did not keep. The default is the largest of 16, 64, 256, 1024 and 4096 whose buffer stays within 128 KiB at 8 slots
    (4096 does not) and whose median launch-to-await latency on the CPU, Metal and CUDA devices is within 2 percent of
    capacity 1. It stays 256 until that latency is measured.
    """

    capacity: int = field(default=256, metadata=SUPPORTED)
    slots: int = field(default=8, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        _bounded("errors.capacity", self.capacity, MAX_CAPACITY)
        _bounded("errors.slots", self.slots, MAX_SLOTS)


@value
class Log:
    """Device logging from kernels: records per launch, argument slots per record, and the transport.

    transport: `ring` works on every backend; `printf` only where the device has a printf (CUDA and the CPU), so a Metal
    target that asks for it gets a TargetError at validation, never a silent switch to the ring.
    debug: the local debug context: records show full source paths and the contents of every argument. By default they
    show the file's name and hide the input contents and tokens a call names.
    A call's level comes from the client's logger when the kernel is compiled, so this group has no level.
    """

    capacity: int = field(default=4096, metadata=SUPPORTED)
    args: int = field(default=8, metadata=SUPPORTED)
    transport: Literal["ring", "printf"] = field(default="ring", metadata=SUPPORTED)
    debug: bool = field(default=False, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        _positive("log.capacity", self.capacity)
        _positive("log.args", self.args)
        if self.transport not in ("ring", "printf"):
            raise SettingError("log.transport", str(self.transport), "ring or printf")
        if not isinstance(self.debug, bool):
            raise SettingError("log.debug", str(self.debug), "true or false")


@value
class Schedule:
    """The numbers that shape an inferred launch, each None for the value krn measured for the target.

    `item_run` is how many consecutive second indices one thread of a gridded `items(n, m)` loop walks (4 on Apple,
    1 elsewhere): a longer run starts fewer threads, each with more to do. `element_threads` and `tile_threads` are the
    threads of the block of an `items` kernel and of a tile kernel, and `unroll` the items one thread of a grid-stride
    `items(n)` loop takes. A kernel is compiled for the values it was captured under, so a change recompiles it.
    """

    item_run: int | None = field(default=None, metadata=SUPPORTED)
    element_threads: int | None = field(default=None, metadata=SUPPORTED)
    tile_threads: int | None = field(default=None, metadata=SUPPORTED)
    unroll: int | None = field(default=None, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        for name in ("item_run", "element_threads", "tile_threads", "unroll"):
            chosen = getattr(self, name)
            if chosen is not None and (isinstance(chosen, bool) or not isinstance(chosen, int) or chosen < 1):
                raise SettingError(f"schedule.{name}", str(chosen), "a positive integer, or None for the target's own")


@value
class Numerics:
    """The numerical contract a launch requests: native by default, while repeatable and portable are satisfied or
    refused with an explained error. Strings and integers are coerced to the enum and the flag combination. `portable`
    names the set a portable request must repeat on, and it is required by that request."""

    reproducibility: Reproducibility = field(default=Reproducibility.NATIVE, metadata=SUPPORTED)
    invariance: Invariance = field(default=Invariance(0), metadata=SUPPORTED)
    portable: Portable | None = field(default=None, metadata=SUPPORTED)

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "reproducibility", Reproducibility(self.reproducibility))
        except ValueError:
            expected = "|".join(Reproducibility)
            raise SettingError("numerics.reproducibility", str(self.reproducibility), expected) from None
        try:
            object.__setattr__(self, "invariance", Invariance(self.invariance))
        except TypeError, ValueError:
            raise SettingError("numerics.invariance", str(self.invariance), "Invariance flags") from None
        if self.portable is not None and not isinstance(self.portable, Portable):
            raise SettingError("numerics.portable", str(self.portable), "a krn.Portable naming targets and dtypes")


@value
class Settings:
    warn: Warn = field(default_factory=Warn, metadata=SUPPORTED)
    debug: Debug = field(default_factory=Debug, metadata=SUPPORTED)
    lib: Lib = field(default_factory=Lib, metadata=SUPPORTED)
    cache: Cache = field(default_factory=Cache, metadata=SUPPORTED)
    precision: Precision = field(default_factory=Precision, metadata=SUPPORTED)
    compile: Compile = field(default_factory=Compile, metadata=SUPPORTED)
    run: Run = field(default_factory=Run, metadata=SUPPORTED)
    errors: Errors = field(default_factory=Errors, metadata=SUPPORTED)
    log: Log = field(default_factory=Log, metadata=SUPPORTED)
    numerics: Numerics = field(default_factory=Numerics, metadata=SUPPORTED)
    schedule: Schedule = field(default_factory=Schedule, metadata=SUPPORTED)
    backend: Backend | None = field(
        default=None, metadata=SUPPORTED
    )  # the instance a launch runs on; None keeps each device's default. `configure` resolves a name, the one way in

    def __post_init__(self) -> None:
        if self.backend is not None and not isinstance(self.backend, Backend):
            raise SettingError("backend", str(self.backend), "a krn.backends instance or a backend name")

    @cached_property
    def key(self) -> str:
        """Stable value key: sets and mappings print sorted, so the key does not follow the string hash seed."""
        return _canonical(self)

    @property
    def records_graphs(self) -> bool:
        """Whether a graph records its launches on its device. A configured backend launches outside the device's
        recorder, so under one a graph replays as plain launches, as it does with run.graphs=False."""
        return self.run.graphs and self.backend is None

    def validate(self, target: Target) -> None:
        """Check target capabilities before compilation or device allocation."""
        for name in ("run", "cache"):
            group = getattr(self, name)
            for item in fields(group):
                if target.vendor not in item.metadata["vendors"] and getattr(group, item.name) is not None:
                    raise TargetError(
                        f"{name}.{item.name}",
                        target.arch,
                        item.metadata["reasons"][target.vendor],
                        item.metadata["instead"],
                    )
        if self.log.transport == "printf" and not target.printf:
            raise TargetError(
                "log.transport='printf'",
                target.arch,
                f"{_DEVICE_NAMES[target.vendor]} has no device printf",
                "set log.transport='ring'",
            )
        if self.numerics.reproducibility is Reproducibility.PORTABLE:
            if (portable := self.numerics.portable) is None:
                raise SettingError("numerics.portable", "None", "a krn.Portable naming targets and float dtypes")
            if target.arch not in portable.targets:
                raise TargetError(
                    "numerics.reproducibility=portable",
                    target.arch,
                    f"the portable set names {', '.join(portable.targets)}, not {target.arch}",
                    f"run on a named target, or add {target.arch} to krn.Portable(targets=...)",
                )

    def configuration[S: DataclassInstance](self, kernel: str, struct: type[S]) -> S:
        """Construct the defaults, then coerce this kernel's overrides by each field's Const argument."""
        defaults = struct()
        # A field whose type names something undefined is skipped: its override is refused as not a Const field.
        resolved = {
            name: evaluated(hint, sys.modules[base.__module__])
            for base in reversed(struct.__mro__)
            for name, hint in hints(base).items()
        }
        annotations = {
            name: hint
            for name, hint in resolved.items()
            if not isinstance(hint, ForwardRef) and not any(isinstance(arg, ForwardRef) for arg in get_args(hint))
        }
        overrides: dict[str, int | float | bool] = {}
        for key, text in self.run.config.items():
            owner, _, name = key.partition(".")
            if owner != kernel:
                continue
            annotation = annotations.get(name)
            if get_origin(annotation) is not Const:
                raise SettingError("run.config", f"{key}={text}", f"a Const field of {struct.__name__}")
            kind = get_args(annotation)[0]
            try:
                if kind is bool:
                    overrides[name] = {"0": False, "1": True, "false": False, "true": True}[text.lower()]
                elif kind in (int, float):
                    overrides[name] = kind(text)
                else:
                    raise ValueError
            except ValueError, KeyError:
                raise SettingError("run.config", f"{key}={text}", f"{kind.__name__} for {key}") from None
        return replace(defaults, **overrides)

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> Self:
        """Parse seeds explicitly; normal work uses current_settings(), never reparses the environment."""
        env = os.environ if environ is None else environ
        target = env.get("KRN_TARGET")
        try:
            run = Run(target=target)
        except ValueError:
            raise SettingError("KRN_TARGET", target or "", "a known target architecture") from None
        cache = env.get("KRN_CACHE_DIR")
        if cache == "" or (cache is not None and "\0" in cache):
            raise SettingError("KRN_CACHE_DIR", cache, "a nonempty filesystem path")
        return cls(run=run, cache=Cache(dir=Path(cache) if cache is not None else None), debug=Debug.from_environ(env))


_lock = RLock()
_scoped: ContextVar[Settings | None] = ContextVar("krn_settings", default=None)
_published: list[Settings] = []  # plain calls not yet entered by a `with`; the last one is the process settings
DERIVATIONS = 64  # the snapshots `configure` keeps, so a scope entered again keys every cache as it did
# each snapshot `configure` made, by the identity of the one it changed and the changes; the entry holds that one, so
# no later snapshot takes its identity while the entry stands
_derivations: dict[tuple[int, tuple[tuple[str, Value], ...]], tuple[Settings, Settings]] = {}


def current_settings() -> Settings:
    """The snapshot for work beginning in this thread/task."""
    scoped = _scoped.get()
    if scoped is not None:
        return scoped
    try:  # one read of the list's last item, which needs no lock, as an emptied list raises
        return _published[-1]
    except IndexError:
        return _seeded


@contextmanager
def snapshot_scope(snapshot: Settings) -> Generator[None]:
    """Keep nested compiler selectors on the request's snapshot."""
    token = _scoped.set(snapshot)
    try:
        yield
    finally:
        _scoped.reset(token)


def retained[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Pin one snapshot throughout a compiler or launch entry, including nested selectors."""

    @wraps(fn)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        token = _scoped.set(current_settings())
        try:
            return fn(*args, **kwargs)
        finally:
            _scoped.reset(token)

    return run


type Value = (
    str
    | int
    | float
    | bool
    | Path
    | Mapping[str, str]
    | Debug
    | Lib
    | Cache
    | Precision
    | Compile
    | BackendCompile
    | Run
    | Warn
    | Errors
    | Log
    | Numerics
    | Invariance
    | Portable
    | Backend
    | None
)


def _canonical(value: Settings | Value | frozenset[str] | tuple[Value, ...]) -> str:
    """The text of a settings value with every set and mapping sorted, since a set's repr follows the string hash seed
    and `Debug.keep` would otherwise key the same plan differently in each process."""
    if isinstance(value, frozenset):
        return "frozenset({" + ", ".join(sorted(_canonical(item) for item in value)) + "})"
    if isinstance(value, Mapping):
        return "{" + ", ".join(sorted(f"{name!r}: {_canonical(item)}" for name, item in value.items())) + "}"
    if isinstance(value, tuple):
        return "(" + ", ".join(_canonical(item) for item in value) + ")"
    if is_dataclass(value) and not isinstance(value, type):
        parts = (f"{item.name}={_canonical(getattr(value, item.name))}" for item in fields(value))
        return f"{type(value).__name__}({', '.join(parts)})"
    return repr(value)


def _change[T: DataclassInstance](snapshot: T, path: list[str], value: Value, dotted: str) -> T:
    name, *tail = path
    if name not in {item.name for item in fields(snapshot)}:
        raise SettingError(dotted, str(value), "a known setting")
    previous = getattr(snapshot, name)
    if tail:
        value = _change(previous, tail, value, dotted)
    elif isinstance(previous, Lib) and isinstance(value, str):
        value = replace(previous, mode=value)
    elif isinstance(previous, Cache) and isinstance(value, str | Path):
        value = Cache(dir=Path(value))
    elif name == "backend" and isinstance(value, str):
        value = resolve(value)
    elif isinstance(
        previous, (Debug, Lib, Cache, Precision, Compile, BackendCompile, Run, Warn, Errors, Log, Numerics)
    ) and not isinstance(value, type(previous)):
        raise SettingError(name, str(value), type(previous).__name__)
    return replace(snapshot, **{name: value})


class Configuration:
    """A plain call publishes globally until a `with` enters it; its context limits the override to the current
    thread/task."""

    def __init__(self, chosen: Settings, token: Token[Settings | None] | None = None) -> None:
        self.chosen = chosen
        self.token = token

    def __enter__(self) -> Settings:
        with _lock:
            for index, item in enumerate(_published):
                if item is self.chosen:
                    del _published[index]
                    break
        if self.token is None:
            self.token = _scoped.set(self.chosen)
        return self.chosen

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        if self.token is not None:
            _scoped.reset(self.token)


FLAT = {
    "cache_dir": "cache.dir",
    "device": "run.device",
    "invariance": "numerics.invariance",
    "portable": "numerics.portable",
    "reproducibility": "numerics.reproducibility",
}
"""Flat keywords of `configure` that name a nested setting."""


def configure(**changes: Value) -> Configuration:
    """Replace full values atomically, accepting dotted keys, flat keywords or group dataclasses."""
    with _lock:
        chosen = _derived(current_settings(), changes)
        if _scoped.get() is not None:
            return Configuration(chosen, _scoped.set(chosen))
        _published.append(chosen)
        return Configuration(chosen)


def _derived(base: Settings, changes: Mapping[str, Value]) -> Settings:
    """The snapshot `changes` make of `base`, the same object each time they are made of it.

    Launch caches compare snapshots by identity, so a scope entered again with the same changes keys them as it did
    and builds no snapshot. A change to a value no dict can key, such as a mapping, makes a new snapshot each time."""
    key = (id(base), tuple(changes.items()))
    try:
        return _derivations[key][1]
    except KeyError:
        if len(_derivations) >= DERIVATIONS:  # the oldest goes, so a loop of ever new changes holds no more than this
            del _derivations[next(iter(_derivations))]
        _derivations[key] = (base, chosen := _changed(base, changes))
    except TypeError:
        chosen = _changed(base, changes)
    return chosen


def _changed(base: Settings, changes: Mapping[str, Value]) -> Settings:
    """`base` with each of `changes` made, by dotted key, flat keyword or group dataclass."""
    chosen = base
    for name, setting in changes.items():
        path = FLAT.get(name, name).split(".")
        chosen = _change(chosen, path, setting, ".".join(path))
    return chosen


class GroupView:
    _path: str
    """Attribute writes publish a new snapshot, never mutate a retained group."""

    def __init__(self, path: str) -> None:
        self.__dict__["_path"] = path

    def __getattr__(self, name: str) -> Value:
        group = current_settings()
        for part in self._path.split("."):
            group = getattr(group, part)
        return getattr(group, name)

    def __setattr__(self, name: str, value: Value) -> None:
        configure(**{f"{self._path}.{name}": value})


class CompileView:
    cuda = GroupView("compile.cuda")
    amd = GroupView("compile.amd")
    metal = GroupView("compile.metal")
    intel = GroupView("compile.intel")


class Config:
    warn = GroupView("warn")
    debug = GroupView("debug")
    lib = GroupView("lib")
    cache = GroupView("cache")
    precision = GroupView("precision")
    compile = CompileView()
    run = GroupView("run")
    errors = GroupView("errors")
    log = GroupView("log")
    numerics = GroupView("numerics")
    schedule = GroupView("schedule")

    def __setattr__(self, name: str, value: Value) -> None:
        configure(**{name: value})


_seeded = Settings.from_environ()
config = Config()
