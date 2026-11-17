"""Repeated work a search skips: a schedule of a program it has already traced, and a source it has already compiled.

A trace is keyed by the semantic identity of the program together with every setting of the schedule, so two programs
that differ in what they compute never share a key. An artifact is keyed by the compiler and the source it wrote, the
digest a pinned reduction records, so different schedules that write the same bytes compile once.
"""

import hashlib

from krn._internals.layers import Identity
from krn.compiler.schedule import Candidate, Pinned


class Dedupe:
    """The traces and artifacts one search has already seen."""

    def __init__(self) -> None:
        self._traces: set[str] = set()
        self._artifacts: dict[str, Candidate] = {}

    def fresh_trace(self, candidate: Candidate, semantic: str) -> bool:
        """True the first time `candidate` is traced for the program whose semantic identity digest is `semantic`
        (a capture's `Composition.key`), and False after: a False means the trace need not be captured again."""
        key = hashlib.sha256(f"{semantic}\n{candidate!r}".encode()).hexdigest()
        if key in self._traces:
            return False
        self._traces.add(key)
        return True

    def fresh_artifact(self, candidate: Candidate, source: str, compiler: Identity) -> Candidate | None:
        """None when this source and compiler are new, which records `candidate` as their schedule; otherwise the
        earlier schedule that wrote the same artifact, so the caller reuses it instead of compiling again."""
        artifact = Pinned.of(candidate, source, compiler).artifact
        earlier = self._artifacts.get(artifact)
        if earlier is None:
            self._artifacts[artifact] = candidate
        return earlier
