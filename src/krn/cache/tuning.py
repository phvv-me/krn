"""Persistent library tuning winners, each with the envelope it was measured in."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class TuningDb:
    """Measured winners on disk, each with the `Envelope.key` of the launch it was measured in. Keys carry library
    versions, so an upgrade measures again. A file in the earlier layout, bare names with no envelopes, reads as
    empty."""

    path: Path
    winners: dict[str, str] = field(default_factory=dict)
    envelopes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            records = json.loads(self.path.read_text())
        except FileNotFoundError, json.JSONDecodeError:
            records = {}
        self.winners = records.get("winners", {})
        self.envelopes = records.get("envelopes", {})

    def put(self, key: str, name: str, envelope: str = "") -> None:
        """Store the winner of `key`; `envelope` is the `Envelope.key` it was measured in, or empty if none was kept."""
        self.winners[key], self.envelopes[key] = name, envelope
        self._save()

    def drop(self, key: str) -> None:
        """Forget the winner of `key`, so the next call measures again."""
        del self.winners[key]
        self.envelopes.pop(key, None)
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps({"winners": self.winners, "envelopes": self.envelopes}, indent=1))
        temporary.replace(self.path)  # atomic, so concurrent processes never read half a file
