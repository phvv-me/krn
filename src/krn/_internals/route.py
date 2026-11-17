"""The route a compiled artifact or a support claim was made on, with every part named once.

A route is the frontend revision that captured the kernel, the adapter that drives it, the lowering compiler path
(nested, outermost first, so a Helion kernel lowered through Triton keeps both names), the native compiler that builds
the source, the execution bridge that loads and launches the result, the runtime that owns the device, the execution
backend when a frontend hands execution to another system (TileLang's `execution_backend`, which is not the target), and
the target. Each part is its own field, so the same target under another bridge or runtime is another route, and no
claim names only a vendor.
"""

from enum import StrEnum, auto
from functools import cached_property

from krn._internals.dataclass import value

from .layers import CompilerIdentity, RuntimeIdentity

FRONTEND = "0.0.1"  # krn's own frontend revision; a route through another frontend names that frontend's revision


@value
class RouteIdentity:
    frontend: str
    adapter: str
    lowering: tuple[CompilerIdentity, ...]
    native: str
    bridge: str
    runtime: RuntimeIdentity
    target: str
    execution_backend: str | None = None

    def __post_init__(self) -> None:
        if not (self.frontend and self.adapter and self.lowering and self.native and self.bridge and self.target):
            raise ValueError(
                f"a route needs a frontend, adapter, lowering, native compiler, bridge and target: {self!r}"
            )

    @cached_property
    def record(self) -> dict[str, str | list[str] | None]:
        """The route as JSON values, one key per part, in the order the artifact and claim records print them."""
        return {
            "frontend": self.frontend,
            "adapter": self.adapter,
            "lowering": [_named(compiler) for compiler in self.lowering],
            "native": self.native,
            "bridge": self.bridge,
            "runtime": _named(self.runtime),
            "execution_backend": self.execution_backend,
            "target": self.target,
        }


def _named(identity: CompilerIdentity | RuntimeIdentity) -> str:
    return f"{identity.name}@{identity.version}:{identity.vendor}"


class Verdict(StrEnum):
    PASS = auto()
    FAIL = auto()
    NOT_RUN = auto()


@value
class SupportClaim:
    """What one route did for one subject, stage by stage. Compiling is not running and running is not accurate, so
    each stage carries its own verdict, and a stage that did not run is NOT_RUN. Accuracy needs a passing execution."""

    route: RouteIdentity
    subject: str
    compile: Verdict
    execute: Verdict = Verdict.NOT_RUN
    accuracy: Verdict = Verdict.NOT_RUN

    def __post_init__(self) -> None:
        if not self.subject:
            raise ValueError(f"a support claim names the subject it is about, got {self!r}")
        if self.accuracy is not Verdict.NOT_RUN and self.execute is not Verdict.PASS:
            raise ValueError(f"accuracy of {self.subject!r} was checked without a passing execution")

    @property
    def supported(self) -> bool:
        """True only when the route compiled, ran and matched the reference. A compile-only claim is never supported."""
        return all(stage is Verdict.PASS for stage in (self.compile, self.execute, self.accuracy))

    @property
    def record(self) -> dict[str, str | dict[str, str | list[str] | None]]:
        return {
            "route": self.route.record,
            "subject": self.subject,
            "compile": self.compile,
            "execute": self.execute,
            "accuracy": self.accuracy,
        }
