"""Profiling kernels: records, reports, benchmarks and stage profiles.

`Profiler` and `span` record regions, `Profile` and its reports read them, `benchmark` and `compare` time kernels,
`latency` times one hot and cold, and `profile_stages` splits a pipeline into its stages. `Tracer` and `Vendor` name
the vendor tracers that feed the records; the `perf` extra installs the ones of this machine.
"""

from .benchmark import BenchSample, benchmark, compare
from .bottleneck.report import ProfileReport
from .enums import Activity, Bound
from .exceptions import FeatureUnavailable, MissingPermission
from .health.core import Diagnosis
from .latency import Latency, latency
from .precision import PrecisionReport, error_report, measure, ulp_distance
from .profiler import Feature, Profiler
from .result import DeviceEvidence, Profile
from .result.efficiency import EfficiencyReport, KernelEfficiency
from .result.models import RegionStat, RegionSummary
from .result.timeline import DeviceTimeline
from .spans import span
from .studies.dispatch import arch_config
from .studies.stages import StageProfile, profile_stages
from .studies.study import Point, Row
from .trace import (
    ActivityRecord,
    BottleneckReport,
    CalibrationScope,
    KernelTrace,
    MemcpyTrace,
    RegionWindow,
    TraceCollector,
    busy_ns,
)
from .tracer import Tracer, Vendor

__all__ = [
    "Activity",
    "ActivityRecord",
    "BenchSample",
    "BottleneckReport",
    "Bound",
    "CalibrationScope",
    "DeviceEvidence",
    "DeviceTimeline",
    "Diagnosis",
    "EfficiencyReport",
    "Feature",
    "FeatureUnavailable",
    "KernelEfficiency",
    "KernelTrace",
    "Latency",
    "MemcpyTrace",
    "MissingPermission",
    "Point",
    "PrecisionReport",
    "Profile",
    "ProfileReport",
    "Profiler",
    "RegionStat",
    "RegionSummary",
    "RegionWindow",
    "Row",
    "StageProfile",
    "TraceCollector",
    "Tracer",
    "Vendor",
    "arch_config",
    "benchmark",
    "busy_ns",
    "compare",
    "error_report",
    "latency",
    "measure",
    "profile_stages",
    "span",
    "ulp_distance",
]
