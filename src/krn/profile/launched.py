from .._internals.dataclass import value


@value
class Launched:
    """One kernel's part of a call's device work (`call.profile_call`): its name in the device's records, its launches
    a call and its device time a call."""

    name: str
    per_call: float
    us: float
