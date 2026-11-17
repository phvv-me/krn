"""One translated reference on one target, recorded at the furthest stage it reached.

The stages are separate claims. A kernel the target refuses is unsupported, one that is explained and built but never
launched is compiled, and one whose launch finished is executed. A reference no probe reached is unrun, never a pass.
"""

import re
from dataclasses import replace
from enum import StrEnum, auto
from pathlib import Path
from typing import Self

from krn._internals.dataclass import value
from krn.errors import CaptureError
from krn.facts.targets import all_targets
from krn.frontend.kernel import Kernel
from krn.runtime.api import HostArgument, place

PLANNED_CAUTION = ":::caution[Planned reference]"
PLANNED_REASON = "planned: the desired API is not runnable yet, so no probe reached it"
LOCAL_SOURCE = re.compile(r"\[local source\]\(([^)]+)\.md\)")


class Stage(StrEnum):
    """How far a reference got on one target, from no attempt to a finished launch."""

    UNRUN = auto()  # no probe reached the reference on this target
    UNSUPPORTED = auto()  # the target refused the reference before a program was built
    COMPILED = auto()  # a program was built and nothing launched it
    EXECUTED = auto()  # a launch on the target finished


@value
class Record:
    """A reference on one target: the stage it reached, why it stopped there, and the code it is made of.

    schedule: the backend decisions chosen for the kernel. helper_statements: the statements of the helper code emitted
    beside it.
    """

    kernel: str
    target: str
    stage: Stage
    reason: str = ""
    schedule: int = 0
    helper_statements: int = 0

    @classmethod
    def unrun(cls, kernel: str, target: str, reason: str) -> Self:
        """A reference no probe reached on `target`, such as a target with no device here."""
        return cls(kernel=kernel, target=target, stage=Stage.UNRUN, reason=reason)


def probe(kernel: Kernel, *args: HostArgument, launch: bool = True) -> Record:
    """Explain `kernel` on the device its arguments live on, then launch it unless `launch` is off.

    A refusal at capture or compile stops the probe at UNSUPPORTED, with the refusal as the reason. The explanation
    builds the program, so a probe that does not launch stops at COMPILED and leaves the arguments untouched.
    """
    device = place(args)
    try:
        explanation = kernel.explain(*args)
    except CaptureError as error:
        return Record(kernel=kernel.name, target=device.target.arch, stage=Stage.UNSUPPORTED, reason=str(error))
    record = Record(
        kernel=explanation.kernel,
        target=explanation.target,
        stage=Stage.COMPILED,
        schedule=len(explanation.decisions),
        helper_statements=sum(size for _, size, _, _ in explanation.helpers),
    )
    if not launch:
        return record
    kernel(*args)
    device.default_stream.record().wait(60)
    return replace(record, stage=Stage.EXECUTED)


def corpus(index: Path) -> tuple[Record, ...]:
    """Every translated reference the index links, unrun on every architecture the tables know.

    Only planned references are in the corpus: a page without the planned caution has no probe here yet, so it is
    refused rather than recorded as unrun.
    """
    links = LOCAL_SOURCE.findall(index.read_text())
    if unplanned := [link for link in links if PLANNED_CAUTION not in (index.parent / f"{link}.md").read_text()]:
        raise ValueError(f"{index}: not planned references, so no probe covers them: {', '.join(unplanned)}")
    targets = all_targets()
    return tuple(Record.unrun(link, target.arch, PLANNED_REASON) for link in links for target in targets)
