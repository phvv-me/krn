"""Kernel families: one contract, several implementations, picked by what the target can do.

A family starts from a portable kernel that every target can run. Specialized variants are added next to it, each with
a rule that says where it applies, and the rules compose the three dispatch styles of `krn`:

    @gemm.variant(targets.NV)                        by type of target, like type_dispatch
    @gemm.variant(arch={"sm_90a"})                     by value, like value_dispatch
    @gemm.variant(requires={Feature.TENSOR_MEMORY})    by capability, which no type or value expresses

Selection picks the most specific rule that matches: a pinned architecture beats a feature set, more required features
beat fewer, and a vendor type beats the portable kernel, a derived vendor type beating its base. Two rules of equal
specificity on one target are an error, and `audit` runs the selection over a list of targets so a missing or ambiguous
case fails in CI, not on the cluster.
Every variant has the signature of the portable kernel, which the type checker verifies, so callers never learn which
one runs. `krn.configure(**{"run.variants": {"gemm": "portable"}})` pins a family
when a specialized variant misbehaves on one system.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Concatenate, overload

from krn._internals.dataclass import node
from krn.debug import Explanation
from krn.errors import TargetError
from krn.facts.targets import Feature, Target
from krn.runtime.api import Device, HostArgument, explain_placement, place
from krn.runtime.settings import Settings, current_settings, retained

from .geometry import Geometry
from .kernel import Kernel, Placed

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class AmbiguousVariant(LookupError):
    """Two variants of one family match a target with the same specificity."""


# The configured signature of a family: its configuration record S, then the parameters P that every variant shares.
type FamilyKernel[S: DataclassInstance, **P] = Kernel[Concatenate[S, P], None, S, P]


def _family_kernel[S: DataclassInstance, **P](fn: Callable[Concatenate[S, P], None]) -> FamilyKernel[S, P]:
    """Build a family's kernel with its configuration named, since the constructor alone types it as the default."""
    return Kernel[Concatenate[S, P], None, S, P](fn)


@node
class Rule:
    """Where a variant applies. Empty fields do not restrict."""

    vendors: tuple[type[Target], ...] = ()
    archs: frozenset[str] = frozenset()
    requires: frozenset[Feature] = frozenset()

    def missing(self, target: Target) -> list[str]:
        """What `target` lacks for this rule, in words. Empty when the rule applies."""
        lacks: list[str] = []
        if self.vendors and not isinstance(target, self.vendors):
            lacks.append("a target of " + " or ".join(vendor.__name__ for vendor in self.vendors))
        if self.archs and target.arch not in self.archs:
            lacks.append("arch " + " or ".join(sorted(self.archs)))
        lacks.extend(f"feature {feature.value}" for feature in sorted(self.requires - target.features))
        return lacks

    def matches(self, target: Target) -> bool:
        return not self.missing(target)

    @property
    def specificity(self) -> tuple[int, int, int]:
        return (int(bool(self.archs)), len(self.requires), max((len(v.__mro__) for v in self.vendors), default=0))


@node
class Selection[S: DataclassInstance, **P]:
    """The variant chosen for a target and the reason, for logs and for the kernel report."""

    kernel: FamilyKernel[S, P]
    name: str
    reason: str


@dataclass(slots=True)
class Family[S: DataclassInstance, **P]:
    """Configured kernels with one configuration type and one signature, one per class of hardware."""

    name: str
    portable: FamilyKernel[S, P]
    variants: dict[str, tuple[Rule, FamilyKernel[S, P]]] = field(default_factory=dict)

    def variant(
        self, *vendors: type[Target], arch: Iterable[str] = (), requires: Iterable[Feature] = ()
    ) -> Callable[[Callable[Concatenate[S, P], None]], FamilyKernel[S, P]]:
        """Register a specialized implementation. Its signature must be the portable kernel's."""
        rule = Rule(vendors, frozenset(arch), frozenset(requires))

        def register(fn: Callable[Concatenate[S, P], None]) -> FamilyKernel[S, P]:
            kernel = _family_kernel(fn)
            self.variants[kernel.name] = (rule, kernel)
            return kernel

        return register

    def select(self, target: Target, settings: Settings | None = None) -> Selection[S, P]:
        settings = settings or current_settings()
        if pinned := settings.run.variants.get(self.name):
            return self._pinned(pinned, target)
        matching = [(rule, name, kernel) for name, (rule, kernel) in self.variants.items() if rule.matches(target)]
        if not matching:
            return Selection(self.portable, "portable", f"no variant applies to {target.arch}")
        best = max(rule.specificity for rule, _, _ in matching)
        winners = [(name, kernel) for rule, name, kernel in matching if rule.specificity == best]
        if len(winners) > 1:
            raise AmbiguousVariant(f"{self.name} on {target.arch}: {', '.join(name for name, _ in winners)} tie")
        name, kernel = winners[0]
        return Selection(kernel, name, f"most specific rule for {target.arch}")

    def _pinned(self, name: str, target: Target) -> Selection[S, P]:
        """A pin is checked like an automatic choice: its name must exist and its rule must apply to the target."""
        if name == "portable":
            return Selection(self.portable, name, "pinned by run.variants")
        if name not in self.variants:
            names = ", ".join(["portable", *self.variants])
            raise LookupError(f"{self.name} has no variant {name!r}; its variants are {names}")
        rule, kernel = self.variants[name]
        if lacks := rule.missing(target):
            raise TargetError(
                f"{self.name} variant {name}",
                target.arch,
                f"its rule needs {' and '.join(lacks)}",
                "pin portable or a variant whose rule this target meets, or remove the run.variants entry",
            )
        return Selection(kernel, name, "pinned by run.variants")

    def audit(self, targets: Iterable[Target], settings: Settings | None = None) -> dict[str, str]:
        """The variant chosen on every target. Raises on an ambiguous case, which is the point of running it in CI."""
        return {target.arch: self.select(target, settings).name for target in targets}

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None: ...
    @overload
    def __call__(self, *args: HostArgument, launch: Geometry, **kwargs: HostArgument) -> None: ...
    @retained
    def __call__(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: HostArgument) -> None:
        device = place((*args, *kwargs.values()))  # the variant must match the device the call is placed on
        self.select(device.target).kernel(*args, launch=launch, **kwargs)

    @retained
    def __getitem__(self, spec: S) -> Placed[P, None]:
        """Launch the variant selected for the device of the calling thread or task, configured as for a template."""
        device = Device.current()
        return self.select(device.target).kernel[spec]

    @retained
    def explain(self, *args: HostArgument, launch: Geometry | None = None) -> Explanation:
        """The explanation of the variant these arguments launch, labelled with the choice that picked it. A refused
        placement is explained with no variant chosen."""
        placement = explain_placement(args)
        if placement.refusal:
            return Explanation.refused(self.name, placement.rows())
        selection = self.select(place(args).target)
        return replace(
            selection.kernel.explain(*args, launch=launch), algorithm=f"{selection.name} ({selection.reason})"
        )


def family[S: DataclassInstance, **P](fn: Callable[Concatenate[S, P], None]) -> Family[S, P]:
    """Declare a family from its portable template kernel."""
    portable = _family_kernel(fn)
    return Family(portable.name, portable)
