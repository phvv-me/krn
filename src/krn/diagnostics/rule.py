from collections.abc import Callable, Mapping

from krn._internals.dataclass import value

from .models import Diagnostic, Fact, Severity, Vendor
from .unknown import Unknown


@value
class Rule:
    """A compile-time performance diagnostic judged only from facts a caller measured for the target.

    facts: the names the verdict reads. An absent or None fact makes the verdict unknown, never clear.
    judge: the message stating the measured numbers when the facts fire the rule, None when they do not.
    reproducer: the file under tests/diagnostics/reproducers/ whose `reproducer` kernel exhibits the pattern.
    """

    id: str
    severity: Severity
    facts: tuple[str, ...]
    targets: tuple[Vendor, ...]
    suggested_fix: str
    reproducer: str
    judge: Callable[[Mapping[str, Fact]], str | None]

    def applies_to(self, vendor: Vendor) -> bool:
        return vendor in self.targets

    def evaluate(self, facts: Mapping[str, Fact | None]) -> Diagnostic | Unknown | None:
        present = {name: fact for name in self.facts if (fact := facts.get(name)) is not None}
        if missing := tuple(name for name in self.facts if name not in present):
            return Unknown(rule=self.id, missing=missing)
        if (message := self.judge(present)) is None:
            return None
        return Diagnostic(
            id=self.id,
            severity=self.severity,
            message=message,
            suggested_fix=self.suggested_fix,
            targets=self.targets,
        )
