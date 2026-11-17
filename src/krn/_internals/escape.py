"""The raw-assembly and intrinsic escapes, parked until #api-escape builds them. Nothing here is exported from `krn`:
each name raises on the host while it is a placeholder, so none may sit in the public surface."""

from collections.abc import Callable
from string.templatelib import Template as TString

from ..facts.targets import Target
from ..types.numbers.scalar import Scalar, planned


class Intrinsic[**P, R]:
    """One typed contract with one lowering text template per target family (design, #api-escape; not built).

    The contract: `@intrinsic` reads the parameter and result annotations (through annotationlib) into the operand and
    result dtypes, and takes an effect, `pure`, `memory` or `barrier`, which the reorder rules read. The effect is
    declared, never inferred from the body, and a call whose operands do not match the declared dtypes is refused by
    capture as an ordinary argument mismatch.

    The lowering: `.lower(family, when=predicate)` registers one template per target family, the vendor keys `nv`,
    `apple`, `amd` and `intel` and the host `cpu`, and `when` picks a row within a family (for example a compute
    capability). Capture takes the first row whose family and predicate match the target. When none matches, capture
    raises `TargetError` with the intrinsic's name as the feature, the target's arch, the reason (no lowering row for
    this target) and the instead (a portable operation, or a lowering for that family). A template must produce the
    declared result dtype, checked when it is registered, so a lowering never changes a declared type.
    """

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return planned("#api-escape")

    def lower[T: Target](
        self, target: type[T], *, when: Callable[[T], bool] | None = None
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        return planned("#api-escape")


def intrinsic[**P, R](fn: Callable[P, R]) -> Intrinsic[P, R]:
    return planned("#api-escape")


def ptx[T: Scalar](template: TString, out: type[T]) -> T:
    """Inline PTX. Interpolations become operands and their dtypes pick the register constraints."""
    return planned("#api-escape")


def amdgcn[T: Scalar](template: TString, out: type[T]) -> T:
    """Inline GCN assembly."""
    return planned("#api-escape")


def msl[T: Scalar](template: TString, out: type[T]) -> T:
    """A raw MSL expression, since Metal has no inline assembly."""
    return planned("#api-escape")
