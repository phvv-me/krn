"""The raise sites a kernel keeps after the passes, which decide whether its launches carry an error buffer."""

from collections import Counter
from pathlib import Path

from ...compiler.ir import Raise as Written
from ...compiler.validity import walk
from ...errors import Span
from . import ops
from .regions import Decision, Kernel
from .regions import walk as walk_ops


class Raises:
    """Each raise site the capture registered, and whether a raise of it is left in the planned kernel. A kernel with
    any site takes a fresh error buffer at every launch and reads it back, so a site the compiler inserted (a division
    by a runtime value, a checked conversion) costs host time on every call even when no lane ever fails."""

    def __init__(self, kernel: Kernel) -> None:
        self.errors = None if kernel.origin is None else kernel.origin.errors
        self.kept = Counter(op.site for op in walk_ops(kernel.body) if isinstance(op, ops.Raise))
        captured = () if kernel.origin is None else kernel.origin.body
        self.inserted = {each.site.id for each in walk(captured) if isinstance(each, Written) and each.generated}

    def decisions(self) -> tuple[Decision, ...]:
        """A decision for each registered site, kept or removed, and one for a buffer no raise needs."""
        if self.errors is None:
            return ()
        sites = [self.errors.sites[identifier] for identifier in range(len(self.errors.sites))]
        found = []
        for site in sites:
            name = self.errors.classes.cls_of(site.class_id).__name__
            written = "the compiler inserted" if site.id in self.inserted else "the kernel writes"
            state, why = ("kept", "so a lane can fail") if self.kept[site.id] else ("removed", "and the passes cut it")
            where = f"{Path(site.file).name}:{site.line} in {site.kernel}"
            span = Span(site.file, site.line, site.column or 1)
            found.append(
                Decision("raises", f"{name} at {where} {state}", f"{written} this raise, {why}", span, value=state)
            )
        if not self.kept:
            found.append(
                Decision(
                    "raises",
                    "an error buffer with no raise left",
                    f"the capture registered {len(sites)} sites and the passes removed them all, yet every launch "
                    "still binds a fresh error buffer and reads it back",
                )
            )
        return tuple(found)
