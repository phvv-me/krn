from importlib import import_module

from ..errors import TargetError
from ..facts.targets import Target
from .backend import Backend
from .lowered import Lowered

BUILTINS = ("nv", "apple", "cpu", "amd", "intel")
__all__ = ["BUILTINS", "Backend", "Lowered", "amd", "apple", "cpu", "intel", "nv", "serves", "serving"]


def __getattr__(attribute: str) -> Backend:
    if attribute not in BUILTINS:
        raise AttributeError(f"module {__name__!r} has no attribute {attribute!r}")
    return import_module(f"krn._internals.{attribute}.backend").backend


def serves(target: Target) -> bool:
    """Whether the backend of the vendor of `target` builds it."""
    return target.vendor in BUILTINS and __getattr__(target.vendor).admits(target)


def serving(target: Target) -> Backend:
    """The backend that builds `target`, its vendor's."""
    if serves(target):
        return __getattr__(target.vendor)
    raise TargetError(
        "a kernel",
        target.arch,
        "no backend builds it",
        "launch or emit it for another target, such as sm_90a, or capture it, which needs no backend",
    )
