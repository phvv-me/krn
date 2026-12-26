import math
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import field, fields, is_dataclass, replace
from functools import cached_property, wraps
from pathlib import Path
from threading import RLock
from types import TracebackType
from typing import TYPE_CHECKING

from .._internals.dataclass import differs, value
from ..compiler.contract import Invariance, Reproducibility
from ..debug import Debug
from ..enums import Mode
from ..errors import SettingError as SettingError
from ..errors import TargetError
from ..facts.portability import Portable
from ..facts.targets import Target

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

MAX_CAPACITY = 1 << 16
MAX_SLOTS = 64


def _whole(name: str, value: int | None, least: int = 1, most: int | None = None) -> None:
    """Refuse a setting that is neither unset nor a whole number of `least` to `most`."""
    if value is not None and (type(value) is not int or value < least or (most is not None and value > most)):
        asked = f"a whole number of at least {least}" + ("" if most is None else f" and at most {most}")
        raise SettingError(name, str(value), asked)


def _flag(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise SettingError(name, str(value), "a boolean")


@value
class Run:
    target: str | None = None
    device: int | str | None = None

    def __post_init__(self) -> None:
        if self.device is not None and not (isinstance(self.device, str) and self.device):
            _whole("run.device", self.device if isinstance(self.device, int) else -1, 0)
        if self.target is not None:
            try:
                Target.of(self.target)
            except ValueError, KeyError:
                raise SettingError("run.target", self.target, "a known target architecture") from None


@value
class Cache:
    """The compiled programs krn keeps on disk between processes."""

    dir: Path | None = None
    disk: bool = True
    disk_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.dir is not None:
            if not str(self.dir) or "\0" in str(self.dir):
                raise SettingError("cache.dir", str(self.dir), "a nonempty filesystem path")
            object.__setattr__(self, "dir", Path(self.dir))
        _flag("cache.disk", self.disk)
        _whole("cache.disk_bytes", self.disk_bytes)

    @property
    def kept(self) -> Path | None:
        """The directory compiled programs are kept in between processes, None with `cache.disk=False`."""
        return self.path if self.disk else None

    @property
    def path(self) -> Path:
        """The configured cache directory, defaulting to `~/.cache/krn`."""
        return self.dir or Path.home() / ".cache" / "krn"


@value
class Dispatch:
    """Whose body runs a product: `mode` for every operation, and the others for one each."""

    mode: str = "auto"
    matmul: str | None = None
    spmv: str | None = None
    spmm: str | None = None

    def __post_init__(self) -> None:
        for each in fields(self):
            if (chosen := getattr(self, each.name)) is not None and chosen not in Mode:
                raise SettingError(f"dispatch.{each.name}", chosen, "|".join(Mode))


@value
class Warn:
    """Conservative warning budgets: half typical GPU resources, any spill, and whole warps."""

    max_casts: int = 64
    max_registers_per_thread: int = 128
    min_occupancy: float = 0.25
    max_spilled_bytes: int = 0
    min_threads_per_block: int = 64
    max_unrolled_instructions: int = 256
    warn_on_unproven_aliasing: bool = True
    warn_on_unfilled_warps: bool = True
    warn_software_fallback: bool = True
    software_fallback_min_instructions: int = 3

    def __post_init__(self) -> None:
        for each in fields(self):
            chosen = getattr(self, each.name)
            if isinstance(each.default, bool):
                _flag(f"warn.{each.name}", chosen)
            elif isinstance(each.default, int):
                _whole(f"warn.{each.name}", chosen, 0)
        if not math.isfinite(self.min_occupancy) or not 0 <= self.min_occupancy <= 1:
            raise SettingError("warn.min_occupancy", str(self.min_occupancy), "a fraction from 0 to 1")


@value
class Errors:
    """What a kernel's uncaught failures record, and how many of them the host gets back."""

    capacity: int = 256
    slots: int = 8

    def __post_init__(self) -> None:
        _whole("errors.capacity", self.capacity, most=MAX_CAPACITY)
        _whole("errors.slots", self.slots, most=MAX_SLOTS)


@value
class Schedule:
    """The numbers that shape an inferred launch, each None for the value krn measured for the target."""

    element_threads: int | None = None
    tile_threads: int | None = None
    unroll: int | None = None

    def __post_init__(self) -> None:
        for each in fields(self):
            _whole(f"schedule.{each.name}", getattr(self, each.name))


@value
class Numerics:
    """The numerical contract a launch requests: native by default, while repeatable and portable are satisfied or
    refused with an explained error. Strings and integers are coerced to the enum and the flag combination."""

    reproducibility: Reproducibility = field(default=Reproducibility.NATIVE)
    invariance: Invariance = field(default=Invariance(0))
    portable: Portable | None = field(default=None)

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
    warn: Warn = field(default_factory=Warn)
    debug: Debug = field(default_factory=Debug)
    dispatch: Dispatch = field(default_factory=Dispatch)
    cache: Cache = field(default_factory=Cache)
    run: Run = field(default_factory=Run)
    errors: Errors = field(default_factory=Errors)
    numerics: Numerics = field(default_factory=Numerics)
    schedule: Schedule = field(default_factory=Schedule)

    def __post_init__(self) -> None:
        for each in fields(self):
            if type(chosen := getattr(self, each.name)) is not each.default_factory:
                raise SettingError(each.name, str(chosen), f"the settings of `{each.name}`")

    @cached_property
    def key(self) -> str:
        """Stable value key: sets and mappings print sorted, so the key does not follow the string hash seed."""
        return _canonical(self)

    def validate(self, target: Target) -> None:
        """Refuse a portable request that names no target, or another one, before anything is compiled for `target`."""
        if self.numerics.reproducibility is not Reproducibility.PORTABLE:
            return
        if (portable := self.numerics.portable) is None:
            raise SettingError("numerics.portable", "None", "a krn.Portable naming targets and float dtypes")
        if target.arch not in portable.targets:
            raise TargetError(
                "numerics.reproducibility=portable",
                target.arch,
                f"the portable set names {', '.join(portable.targets)}, not {target.arch}",
                f"run on a named target, or add {target.arch} to krn.Portable(targets=...)",
            )


_lock = RLock()
_scoped: ContextVar[Settings | None] = ContextVar("krn_settings", default=None)
_published: list[Settings] = []
DERIVATIONS = 64
_derivations: dict[tuple[int, tuple[tuple[str, Value], ...]], tuple[Settings, Settings]] = {}


def current_settings() -> Settings:
    """Read the scoped settings or the latest published snapshot."""
    if (scoped := _scoped.get()) is not None:
        return scoped
    if not _published:
        return _defaults
    return tail[0] if (tail := _published[-1:]) else _defaults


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
    | frozenset[str]
    | Debug
    | Dispatch
    | Cache
    | Run
    | Warn
    | Errors
    | Numerics
    | Invariance
    | Portable
    | Schedule
    | None
)


def _canonical(value: Settings | Value | tuple[Value, ...]) -> str:
    """The text of a settings value: what differs from its defaults, with every set and mapping sorted.

    A set's repr follows the string hash seed, so `Debug.keep` would otherwise key the same plan differently in each
    process, and a setting that krn adds or drops leaves the key of a call that never set it."""
    if isinstance(value, frozenset):
        return "frozenset({" + ", ".join(sorted(_canonical(item) for item in value)) + "})"
    if isinstance(value, Mapping):
        return "{" + ", ".join(sorted(f"{name!r}: {_canonical(item)}" for name, item in value.items())) + "}"
    if isinstance(value, tuple):
        return "(" + ", ".join(_canonical(item) for item in value) + ")"
    if is_dataclass(value) and not isinstance(value, type):
        parts = (f"{f.name}={_canonical(held)}" for f in fields(value) if differs(held := getattr(value, f.name), f))
        return f"{type(value).__name__}({', '.join(parts)})"
    return repr(value)


def _change[T: DataclassInstance](snapshot: T, path: list[str], value: Value, dotted: str) -> T:
    name, *tail = path
    if name not in {item.name for item in fields(snapshot)}:
        raise SettingError(dotted, str(value), "a known setting")
    previous = getattr(snapshot, name)
    if tail:
        value = _change(previous, tail, value, dotted)
    elif isinstance(previous, Dispatch) and isinstance(value, str):
        value = replace(previous, mode=value)
    elif isinstance(previous, Cache) and isinstance(value, str | Path):
        value = Cache(dir=Path(value))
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
    "target": "run.target",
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
    """The snapshot `changes` make of `base`, the same object each time they are made of it."""
    key = (id(base), tuple(changes.items()))
    try:
        return _derivations[key][1]
    except KeyError:
        if len(_derivations) >= DERIVATIONS:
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


_defaults = Settings()
