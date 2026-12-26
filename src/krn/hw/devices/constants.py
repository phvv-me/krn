"""Values the device modules share."""

from collections.abc import Mapping

from ...facts.targets import Feature

PROBED: dict[str | None, Mapping[Feature, bool]] = {}
