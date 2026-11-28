from enum import StrEnum, auto

from .._internals.dataclass import node
from ..errors import TargetError
from ..facts.targets import Dtype, Target
from ..quantization import Format, Plain16, Plain32, PlainBF16
from ..runtime.settings import Policy, Settings, current_settings


class Route(StrEnum):
    NATIVE = auto()
    DECODE = auto()


@node
class Resolution[F: Format]:
    """The outcome for one ladder on one target. `reason` lists why the rungs above `storage` were skipped."""

    ladder: str
    storage: F
    compute: Format
    route: Route
    reason: str

    def __str__(self) -> str:
        return f"{self.ladder}: store {self.storage.name}, multiply {self.compute.name} ({self.route}); {self.reason}"


def _decode_target(target: Target) -> Format:
    """The format a decoded product runs in: float16 if the unit multiplies it, else bfloat16, else float32."""
    for token, fmt in ((Dtype.F16, Plain16()), (Dtype.BF16, PlainBF16())):
        if token in target.mma:
            return fmt
    return Plain32()


@node
class Ladder[F: Format]:
    """Formats from narrow to wide by element bits.

    Among equal widths the earlier rung is preferred (NVFP4 before MXFP4, since its scales are finer). Construction
    checks that the widths do not decrease."""

    name: str
    rungs: tuple[F, ...]
    policy: Policy = Policy.COMPUTE_BOUND

    def __post_init__(self) -> None:
        widths = [rung.elem.bits for rung in self.rungs]
        if widths != sorted(widths):
            raise ValueError(f"ladder {self.name!r} must list rungs from narrow to wide, got {widths}")

    def resolve(self, target: Target, settings: Settings | None = None) -> Resolution[F]:
        """Pick a rung for this target.

        Under COMPUTE_BOUND the narrowest rung with a native product wins. Under MEMORY_BOUND the narrowest width wins,
        a native rung of that width first, and a wider native format decodes it.
        """
        settings = settings or current_settings()
        floor = settings.precision.floor_bits or 0
        if pin := settings.precision.pins.get(self.name):
            result = self._pinned(target, pin)
            if result.storage.elem.bits < floor:
                raise TargetError(
                    f"precision.pins.{self.name}",
                    target.arch,
                    f"{pin} is below the {floor}-bit precision floor",
                    "choose a wider rung or explicitly lower precision.floor_bits",
                )
            return result
        usable = [rung for rung in self.rungs if rung.elem.bits >= floor]
        dropped = [f"{rung.name} is under the {floor}-bit floor" for rung in self.rungs if rung not in usable]
        if (settings.precision.policy or self.policy) is Policy.MEMORY_BOUND and usable:
            tier = [rung for rung in usable if rung.elem.bits == usable[0].elem.bits]
            rung = next((r for r in tier if target.mma_native(r)), tier[0])
            return self._outcome(target, rung, dropped, "narrowest width, memory bound")
        skipped = [f"{rung.name} has no native product on {target.arch}" for rung in usable]
        for rung in usable:
            if target.mma_native(rung):
                cut = skipped[: usable.index(rung)]
                return self._outcome(target, rung, [*dropped, *cut], "narrowest native rung")
        raise TargetError(
            f"precision ladder {self.name}",
            target.arch,
            "; ".join(dropped + skipped) or "the ladder is empty",
            "provide a wider supported rung or explicitly lower precision.floor_bits",
        )

    def _outcome(self, target: Target, rung: F, notes: list[str], why: str) -> Resolution[F]:
        route = Route.NATIVE if target.mma_native(rung) else Route.DECODE
        compute = rung if route is Route.NATIVE else _decode_target(target)
        return Resolution(self.name, rung, compute, route, "; ".join([why, *notes]))

    def _pinned(self, target: Target, pin: str) -> Resolution[F]:
        match [rung for rung in self.rungs if rung.name == pin]:
            case [rung]:
                return self._outcome(target, rung, [], f"pinned to {pin} by precision.pins")
            case _:
                names = [rung.name for rung in self.rungs]
                raise LookupError(f"ladder {self.name!r} has no rung {pin!r}; rungs: {names}")
