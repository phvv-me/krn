"""benchmarks.json, the site feed: the headline, the compatibility matrix, the target facts, the maturity rows, the
same-machine CPU and GPU split, the raw records, and the rules and units that give them, in one schema whose `version`
field changes with its shape. `json_schema()` describes that shape and is written beside the feed as
benchmarks.schema.json. Every figure is the one the pages print, so a site reads the same numbers."""

import dataclasses
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from .._values import value
from .facts import Family, Target
from .gold import GoldTable
from .model import REFERENCES, Benchmarks
from .pages.compatibility import State
from .pages.headline import Headline
from .pages.raw import hardware_slug, record_id, source_changed
from .peaks import PeakTable
from .ranks import TIE
from .split import splits

type JSON = Mapping[str, JSON] | Sequence[JSON] | str | int | float | bool | None

SCHEMA = "krn.benchmarks"
VERSION = 2
SCHEMA_ID = "https://krn.dev/schemas/krn.benchmarks/2.json"
UNITS = {
    "median_ns": "nanoseconds, the median of the timed calls",
    "p10_ns": "nanoseconds, the 10th percentile of the timed calls",
    "p90_ns": "nanoseconds, the 90th percentile of the timed calls",
    "disputed_ns": "nanoseconds, the medians of same-source timed runs of one device, which differ by over 10 percent",
    "runs": "the timed runs of the cell; 1 is a single run, and the cell's figures rest on it alone",
    "failures": "(status, error) of each run of the cell that did not time it, when the preferred run did",
    "clock": (
        "host: the host wall time of one synchronized call, the clock every ranking uses; child: the child process's "
        "host time per call (Mojo, Julia), shown and never ranked"
    ),
    "device_index": "the ordinal of the device the host timed on, as the process sees it; None on a CPU",
    "rejected": "true when the drift left [0.97, 1.03]: the harness's verdict, which no ranking may use",
    "conditions": (
        "what the device showed around the samples: sm_mhz_median (MHz), temperature_c_median (degrees Celsius), "
        "power_limit_w_median (watts), throttle_reasons (NVML clock event reasons), paused_s (seconds the thermal "
        "guard "
        "held samples back), thermal_ok, persistence_mode, low_power_mode (macOS)"
    ),
    "rcv": "a fraction: the relative spread of the timed calls",
    "drift": "a ratio of the late to the early timed calls; the protocol's band is 0.97 to 1.03",
    "max_error": "the largest absolute difference from the reference's output, in the example's output units",
    "max_ulp": (
        "the largest difference from the reference's output in spacings of the output's dtype at the reference's "
        "magnitude; a row above the ulp bound of its example is loose and is not ranked"
    ),
    "bytes": "bytes the example's work moves, as the record counts them",
    "flop": "floating point operations the example's work counts, as the record counts them",
    "sol_ns": "nanoseconds, the shortest time the work can take at the device's peak for the example's dtype",
    "sol_fraction": "a fraction: sol_ns over median_ns, for a checked row only",
    "achieved_gb_s": "GB/s the work moves over its median, for a checked row only",
    "achieved_tflop_s": "TFLOP/s the work counts over its median, for a checked row only",
    "bandwidth": "GB/s, the peak of the device in its spec or derivation",
    "rates": "TFLOP/s (TOPS for an integer dtype), the peak of the device for its dtype in its spec or derivation",
    "speedup": "a ratio: the reference route's median over the version's, at the largest size class both are correct",
    "fraction": "a fraction of speed of light, against the example's dtype peak",
    "tokens": "tokens of the minimized implementation: DeepSeek V4.1 and Kimi K3.1 counts, and their geometric mean",
    "lines": "lines of the minimized implementation",
}


@value
class InputFile:
    """One file the tables were built from: its name, its SHA-256 and the rows or entries the tables read from it."""

    name: str
    sha256: str
    rows: int


@value
class Manifest:
    """The inputs of one report: the lake's bench and census files and the target and maturity inputs, each with its
    hash, what the tables left out (files the lake does not hold, undated records, orphan records of an uncounted
    version), and the revision of the generator that wrote them."""

    files: list[InputFile]
    inputs: list[InputFile]
    dropped: int
    undated: int
    clock_rejected: int
    orphans: int
    revision: str | None


RULES = {
    "size_metric": "geometric mean of the DeepSeek V4.1 and Kimi K3.1 counts of the implementation",
    "size_tie": [0.90, 1.11],
    "speed_tie": TIE,
    "speed_tie_meaning": f"a speed ratio within {TIE:.0%} of 1 is a tie (a report choice, not a CONTRIBUTING rule)",
    "correct": "a verdict against the reference at a size class; a timed row has a time and no verdict",
    "ranking": "kernel languages before library references; GPU speedup geomean, then CPU; tuned after its base",
    "variants": (
        "a variant (the registry's variant_of) sits under its base and is marked; it never displaces the base in the "
        "size rank or in the shortest-kernel statement"
    ),
    "superseded": "one cell per machine, example, size class and language: the latest measured_at",
}


def payload(
    bench: Benchmarks,
    board: Headline,
    states: list[State],
    peaks: PeakTable,
    gold: GoldTable,
    facts: list[Target],
    families: list[Family],
    manifest: Manifest,
) -> JSON:
    """The export of one report: its schema, version, units, rules and manifest, then the layers the pages read."""
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "units": UNITS,
        "manifest": dataclasses.asdict(manifest),
        "rules": {"reference": {str(ran_on): route for ran_on, route in REFERENCES.items()}, **RULES},
        "headline": {
            "hardware": [{"slug": hw.slug, **dataclasses.asdict(hw)} for hw in board.hardware],
            "rows": [dataclasses.asdict(row) for row in board.rows],
            "best_known": {slug: dataclasses.asdict(best) for slug, best in board.best.items()},
            "krn_vs_best_known": {slug: dataclasses.asdict(versus) for slug, versus in board.versus.items()},
        },
        "cpu_against_gpu": [
            {
                "host": row.host,
                "example": row.example,
                "size_class": row.size,
                "ratio": row.ratio,
                "gpu": {"language": row.gpu.language, "median_ns": row.gpu.ns},
                "cpu": {"language": row.cpu.language, "median_ns": row.cpu.ns},
            }
            for row in splits(bench)
        ],
        "compatibility": [dataclasses.asdict(state) for state in states],
        "targets": [
            {
                "arch": target.arch,
                "vendor": target.vendor,
                "warp_size": target.warp_size,
                "shared_bytes": target.shared_bytes,
                "features": sorted(target.features),
                "storage": sorted(target.storage),
                "mma": sorted(target.mma),
            }
            for target in facts
        ],
        "maturity": [dataclasses.asdict(family) for family in families],
        "examples": [{"name": example, "label": bench.labels[example]} for example in bench.examples],
        "tokens": [dataclasses.asdict(count) for count in bench.counted.values()],
        "records": [
            {
                "record_id": record_id(m),
                "hardware": hardware_slug(m),
                **dataclasses.asdict(m),
                "source_changed": source_changed(bench, m),
            }
            for m in bench.measurements
        ],
        "peaks": {
            machine: {str(ran_on): dataclasses.asdict(peak) for ran_on, peak in placements.items()}
            for machine, placements in peaks.machines.items()
        },
        "gold": {
            example: {platform: dataclasses.asdict(entry) for platform, entry in platforms.items()}
            for example, platforms in gold.entries.items()
        },
    }


def json_schema() -> JSON:
    """The JSON Schema (draft 2020-12) of benchmarks.json at this schema version: the required top level, and the shape
    of each layer the feed carries."""
    text = {"type": "string"}
    count = {"type": "integer", "minimum": 0}
    nullable_number = {"type": ["number", "null"]}
    nullable_text = {"type": ["string", "null"]}
    input_file = {
        "type": "object",
        "required": ["name", "sha256", "rows"],
        "properties": {"name": text, "sha256": text, "rows": count},
    }
    cell = {
        "type": "object",
        "required": ["ran", "correct", "written", "outcomes"],
        "properties": {
            "ran": {"type": "boolean"},
            "speedup": nullable_number,
            "fraction": nullable_number,
            "correct": {"type": "integer", "minimum": 0},
            "written": {"type": "integer", "minimum": 0},
            "outcomes": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
        },
    }
    record = {
        "type": "object",
        "required": ["record_id", "hardware", "example", "language", "size_class", "status", "ran_on"],
        "properties": {
            "record_id": text,
            "hardware": text,
            "example": text,
            "language": text,
            "size_class": {"enum": ["small", "mid", "kb"]},
            "status": {"enum": ["correct", "loose", "timed", "failed", "unsupported", "skipped", "timeout"]},
            "ran_on": {"enum": ["gpu", "cpu", "unknown"]},
            "median_ns": nullable_number,
            "sol_fraction": nullable_number,
            "clock": {"enum": ["host", "child", None]},
            "device_index": {"type": ["integer", "null"], "minimum": 0},
            "runs": {"type": "integer", "minimum": 0},
            "failures": {
                "type": "array",
                "items": {"type": "array", "prefixItems": [text, nullable_text], "minItems": 2, "maxItems": 2},
            },
            "rejected": {"type": ["boolean", "null"]},
            "conditions": {
                "type": ["object", "null"],
                "properties": {
                    "thermal_ok": {"type": "boolean"},
                    "paused_s": {"type": "number", "minimum": 0},
                    "sm_mhz_median": nullable_number,
                    "temperature_c_median": nullable_number,
                    "power_limit_w_median": nullable_number,
                    "throttle_reasons": {"type": ["array", "null"], "items": text},
                    "persistence_mode": {"type": ["boolean", "null"]},
                    "low_power_mode": {"type": ["boolean", "null"]},
                },
            },
            "source_changed": {"type": "boolean"},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": f"{SCHEMA} version {VERSION}",
        "type": "object",
        "required": [
            "schema",
            "version",
            "generated",
            "units",
            "manifest",
            "rules",
            "headline",
            "compatibility",
            "records",
        ],
        "properties": {
            "schema": {"const": SCHEMA},
            "version": {"const": VERSION},
            "generated": text,
            "units": {"type": "object", "additionalProperties": text},
            "manifest": {
                "type": "object",
                "required": ["files", "inputs", "dropped", "undated", "clock_rejected", "orphans", "revision"],
                "properties": {
                    "files": {"type": "array", "items": input_file},
                    "inputs": {"type": "array", "items": input_file},
                    "dropped": count,
                    "undated": count,
                    "clock_rejected": count,
                    "orphans": count,
                    "revision": nullable_text,
                },
            },
            "rules": {"type": "object"},
            "headline": {
                "type": "object",
                "required": ["hardware", "rows", "best_known", "krn_vs_best_known"],
                "properties": {
                    "hardware": {"type": "array", "items": {"type": "object", "required": ["slug", "label"]}},
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["language", "base", "kind", "variant", "cells"],
                            "properties": {
                                "language": text,
                                "base": nullable_text,
                                "kind": {"enum": ["kernel", "library"]},
                                "variant": text,
                                "lines": nullable_number,
                                "deepseek": nullable_number,
                                "kimi": nullable_number,
                                "size_ratio": nullable_number,
                                "cells": {"type": "object", "additionalProperties": cell},
                            },
                        },
                    },
                    "best_known": {"type": "object"},
                    "krn_vs_best_known": {"type": "object"},
                },
            },
            "cpu_against_gpu": {"type": "array", "items": {"type": "object"}},
            "compatibility": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["example", "language", "hardware", "state", "reason"],
                    "properties": {"state": text, "reason": text},
                },
            },
            "targets": {"type": "array", "items": {"type": "object", "required": ["arch", "vendor", "features"]}},
            "maturity": {"type": "array", "items": {"type": "object", "required": ["family", "level"]}},
            "records": {"type": "array", "items": record},
            "tokens": {"type": "array", "items": {"type": "object"}},
            "examples": {"type": "array", "items": {"type": "object", "required": ["name", "label"]}},
            "peaks": {"type": "object"},
            "gold": {"type": "object"},
        },
    }
