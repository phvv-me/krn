"""The backends a kernel can run on: one instance each, shared by every device it serves, and the registry ranking them.

`cuda_python` is the default NVIDIA backend. `cutile` and `cute` are tile backends, which run where their packages are
installed and are never a default. Each builtin instance lives in a private module that imports its stack, and the
stacks import the runtime, which imports this package, so an instance is imported on first use. A vendor package adds
its backend by calling `register` with its instance when it is imported: `choose` and `serving` then find it after the
builtins, and a name a builtin already holds stays the builtin's.

A route is one backend in the registry, with its rank. `choose` consults the routes in rank order and takes the first
that admits the target, keeping the reason each earlier route was not chosen; a route after the chosen one is never
imported.
"""

import threading
from collections.abc import Iterator
from importlib import import_module
from typing import TYPE_CHECKING

from krn._internals.dataclass import value
from krn.backends.backend import Backend
from krn.backends.lowered import Lowered
from krn.errors import SettingError, TargetError
from krn.facts.targets import Target

if TYPE_CHECKING:
    from krn.backends._cpu import cpu
    from krn.backends._cuda_python import cuda_python
    from krn.backends._cute import cute
    from krn.backends._cutile import cutile
    from krn.backends._metal import metal

# The builtins in rank order: the first that admits a target serves it, so a tile backend is never the default, and the
# host CPU ranks after the GPUs.
BUILTINS = ("cuda_python", "metal", "cpu", "cutile", "cute")
__all__ = [
    "BUILTINS",
    "Backend",
    "Choice",
    "Lowered",
    "Route",
    "choose",
    "cpu",
    "cuda_python",
    "cute",
    "cutile",
    "metal",
    "register",
    "resolve",
    "routes",
    "serving",
]
_LOCK = threading.Lock()  # guards _REGISTERED, which free-threaded Python may write from several threads
_REGISTERED: dict[str, Backend] = {}


@value
class Route:
    """One backend in the registry and its rank: the position `choose` consults it in, lower first. `dialects` names the
    printers its targets use, and `admits` asks whether it builds a target."""

    backend: Backend
    rank: int

    @property
    def name(self) -> str:
        return self.backend.name

    @property
    def dialects(self) -> frozenset[str]:
        return frozenset(target.dialect for target in self.backend.targets())

    def admits(self, target: Target) -> bool:
        return self.backend.may_admit(target) and target in self.backend.targets()

    def available(self) -> bool:
        """Whether this machine can run the route's backend now, which `choose` does not ask."""
        return self.backend.is_available()


@value
class Choice:
    """How the registry serves one target: the route that builds it, or None when no route does, and each earlier route
    that did not, with the reason."""

    target: Target
    chosen: Route | None
    rejected: tuple[tuple[Route, str], ...] = ()


def __getattr__(attribute: str) -> Backend:
    if attribute not in BUILTINS:
        raise AttributeError(f"module {__name__!r} has no attribute {attribute!r}")
    return _instance(attribute)


def register(backend: Backend) -> None:
    """Add `backend` after the builtins, under its `name`. Registering the same instance again is a no-op; another
    instance under a name a builtin or a registered backend holds is refused."""
    builtin = next((found for found in _builtins() if found.name == backend.name), None)
    with _LOCK:
        held = _REGISTERED.setdefault(backend.name, backend) if builtin is None else builtin
    if held is not backend:
        raise ValueError(f"backend name {backend.name!r} is held by {held!r}, so {backend!r} cannot register under it")


def routes() -> Iterator[Route]:
    """The routes in rank order: each builtin, imported as it is reached, then the registered backends in the order they
    registered."""
    for rank, attribute in enumerate(BUILTINS):
        yield Route(backend=_instance(attribute), rank=rank)
    with _LOCK:
        registered = tuple(_REGISTERED.values())
    for rank, backend in enumerate(registered, start=len(BUILTINS)):
        yield Route(backend=backend, rank=rank)


def choose(target: Target) -> Choice:
    """The first route in rank order that admits `target`. A route before it that does not admit the target is kept with
    the vendor it builds instead, so an error can say what each candidate builds."""
    rejected: list[tuple[Route, str]] = []
    for route in routes():
        if route.admits(target):
            return Choice(target=target, chosen=route, rejected=tuple(rejected))
        rejected.append((route, f"does not build {target.arch}"))
    return Choice(target=target, chosen=None, rejected=tuple(rejected))


def resolve(name: str) -> Backend:
    """The backend `name` names, the one spelling that `configure(backend=...)` takes. An unknown name is refused with
    the names that exist."""
    backends = {route.name: route.backend for route in routes()}
    if name not in backends:
        raise SettingError("backend", name, f"one of {', '.join(backends)}")
    return backends[name]


def serving(target: Target) -> Backend:
    """The backend an unconfigured launch or emission of `target` uses: the chosen route's backend."""
    choice = choose(target)
    if choice.chosen is not None:
        return choice.chosen.backend
    reasons = "; ".join(f"{route.name} {reason}" for route, reason in choice.rejected)
    raise TargetError(
        "emitting or inspecting a kernel",
        target.arch,
        f"no backend builds it: {reasons}, and the AMD (hip-python or FlyDSL) and Intel (llvmlite SPIR-V) backends are "
        "not built yet",
        "emit or inspect a kernel for an NVIDIA target such as sm_90a, or capture it, which needs no backend",
    )


def _builtins() -> Iterator[Backend]:
    """The builtin instances in preference order, each imported when it is reached."""
    for attribute in BUILTINS:
        yield _instance(attribute)


def _instance(attribute: str) -> Backend:
    return getattr(import_module(f"{__name__}._{attribute}"), attribute)
