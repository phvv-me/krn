from .._internals.dataclass import value


@value
class Spend:
    """One module's part of a call's host time (`call.profile_call`).

    `where` is a krn module's path in the package, another package's module or a native function; `top` the function
    that spends the most of it; `us` its self time a call, scaled to the steady time, and `calls` its calls a call."""

    where: str
    top: str
    us: float
    calls: float
