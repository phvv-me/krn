"""The part of PyObjC's objc that reads the private IOReport library, whose functions `loadBundleFunctions` declares,
and the autorelease pool the Metal runtime drains around a vendor's encoding."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager

from Foundation import NSDictionary

class objc_object:
    def __init__(self, *, c_void_p: int) -> None: ...

def loadBundleFunctions[R](
    bundle: None,
    module_globals: dict[str, Callable[..., R]],
    functions: Sequence[tuple[str, bytes] | tuple[str, bytes, str, Mapping[str, Mapping[str, bool]]]],
) -> None: ...
def autorelease_pool() -> AbstractContextManager[None]: ...
def pyobjc_id(value: NSDictionary | objc_object) -> int: ...
