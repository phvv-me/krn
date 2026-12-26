import inspect
from functools import cache

from ..frontend.fluent import Fluent
from .operation import registered
from .operation_source import named_function

NORMALIZERS = frozenset({"log_softmax", "softmax"})


def is_operation(dotted: str) -> bool:
    """Whether a dotted name, such as `krn.math.exp`, names a registered operation. A missing name is not one."""
    try:
        function = named_function(dotted)
    except AttributeError:
        return False
    return registered(function)


@cache
def delegate_target(owner: type, name: str) -> str | None:
    """The dotted name of the operation the method `name` of `owner` lowers as, or None when it is not a delegate: a
    property named as a reduction, or a method of `Fluent` or a normalizer named as a function of `krn.math`."""
    static = inspect.getattr_static(owner, name, None)
    if isinstance(static, property):
        target = f"krn.frontend.reductions.{name}"
    elif name in vars(Fluent) or name in NORMALIZERS:
        target = f"krn.math.{name}"
    else:
        return None
    return target if is_operation(target) else None
