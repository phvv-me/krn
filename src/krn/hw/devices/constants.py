"""Values the device modules share."""

from collections.abc import Mapping

from ...facts.targets import Feature

# What each architecture's probe compile answered in this process, written by `probe.probe_compile` and named by
# `Capabilities.table` where it differs from the answer kept.
PROBED: dict[str | None, Mapping[Feature, bool]] = {}
