"""What a repeatable launch declares: every value that can change the bits of the same inputs on the same target. Two
launches whose envelopes are equal must agree bit for bit, so the envelope is part of every cache key that stores their
results. A value a launch does not use reads zero or "none"; a value krn does not probe reads "not probed"."""

import json
from dataclasses import asdict, fields
from typing import TYPE_CHECKING, Self

from krn._internals.dataclass import value

from ..errors import TargetError

if TYPE_CHECKING:
    from krn.runtime.api import Device


@value
class Envelope:
    """The algorithm, target, toolchain, workspace, stream and launch settings a repeatable result depends on.

    stream: the stream assumption, "single" or the number of streams the launches share. threads: CPU threads, 0 for the
    library's own choice (`LibOptions.threads`). lanes: the tile reduction lanes, 0 when no tile reduction applies.
    tuning: "static" for the static preference of the target, or the algorithm of the stored winner the launch used.
    seed: the random seed, None until krn has a random primitive.
    """

    algorithm: str
    target: str
    compiler: str
    driver: str
    library: str
    workspace_bytes: int
    stream: str
    threads: int
    lanes: int
    tuning: str
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.workspace_bytes < 0 or self.threads < 0 or self.lanes < 0:
            raise ValueError(
                f"workspace_bytes, threads and lanes must be non-negative, got {self.workspace_bytes}, "
                f"{self.threads}, {self.lanes}"
            )

    @classmethod
    def of(cls, device: Device, subject: str) -> Self:
        """The live values of one kernel launch of `subject` on `device`: the toolchain that builds it and the driver
        the device reports. A kernel enqueues on one stream, calls no library, allocates no workspace, has no tile lanes
        of its own, has no CPU worker threads and takes no stored winner, so those read zero, "single" or "static"."""
        return cls(
            algorithm=subject,
            target=device.target.arch,
            compiler=device.toolchain,
            driver=device.adapter.driver or "not probed",
            library="none",
            workspace_bytes=0,
            stream="single",
            threads=0,
            lanes=0,
            tuning="static",
        )

    def verify(self, previous: Self) -> None:
        """Raise TargetError naming each field whose value differs from the envelope `previous` a result was recorded
        under, with both values."""
        changed = [
            f"{field.name} {getattr(previous, field.name)!r} -> {getattr(self, field.name)!r}"
            for field in fields(self)
            if getattr(self, field.name) != getattr(previous, field.name)
        ]
        if changed:
            raise TargetError(
                "repeatable envelope",
                self.target,
                "; ".join(changed),
                "re-record the results under this envelope, or restore the toolchain, library, workspace and tuning "
                "they were recorded with",
            )

    @property
    def key(self) -> str:
        """Every field as a cache key part, so two envelopes that differ anywhere never share a stored result."""
        return self.to_json()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
