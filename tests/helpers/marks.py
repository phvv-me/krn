"""Classify each test by the devices it needs, admit it against what the machine has, and refuse undeclared devices.

A test declares a device through its signature (a device fixture), its parameters (`backend`, `runner`, `run`,
`table_device` with the value `cuda`) or a `requires(...)` mark. Collection only reads those declarations and
never probes hardware; the machine is probed at setup, and only for a test that declares a device.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Self

import pytest

from krn._internals.compat.requirement import Requirement
from krn.errors import HardwareError
from krn.facts.targets import Dtype, Feature, Target
from krn.hw import System

DEVICE_FIXTURES: Mapping[str, str] = {"gpu": "cuda", "family_card": "cuda", "card_and_debugger": "cuda"}
TESTS = Path(__file__).resolve().parents[1]
SUITES = frozenset({"integration", "properties"})  # every test in them runs on a card, so each is `hardware`
BACKEND_PARAMS = ("backend", "runner", "run", "table_device")


def _suite(item: pytest.Item) -> str | None:
    """The folder under tests/ that holds `item`, or None for an item outside tests/. The leaderboard's versions never
    reach here: kbench times them with no conftest above `tests/bench`."""
    return item.path.relative_to(TESTS).parts[0] if item.path.is_relative_to(TESTS) else None


MARKED_BACKENDS = ("cuda",)
_VENDOR_BACKENDS = {"nv": "cuda", "amd": "hip"}  # a vendor without a launching backend has no lane
_BACKEND_NAMES = {"cpu": "CPU", "cuda": "CUDA", "hip": "HIP"}
_MEMORY_FEATURES = {
    "shared": Feature.SHARED_MEMORY,
    "tensor_memory": Feature.TENSOR_MEMORY,
    "cluster_shared": Feature.CLUSTERS,
}
_CURRENT = pytest.StashKey[pytest.Item]()


def backend_of(fixture: str) -> str | None:
    """The backend a fixture needs, or None when it is no device fixture."""
    return DEVICE_FIXTURES.get(fixture)


def requirements(item: pytest.Item) -> tuple[Requirement, ...]:
    """The `requires(...)` marks of a test as requirements; a bad key or value fails collection with its message, and a
    positional argument, which would be dropped without a word, is refused."""
    marks = tuple(item.iter_markers("requires"))
    if any(mark.args for mark in marks):
        raise pytest.UsageError("requires: give keywords only, such as requires(backend='cuda')")
    try:
        return tuple(Requirement.of(**mark.kwargs) for mark in marks)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error


def declared(item: pytest.Item) -> frozenset[str]:
    """The device backends a test declares through its markers, which the collection hook derives."""
    return frozenset(name for name in MARKED_BACKENDS if item.get_closest_marker(name) is not None)


@dataclass(frozen=True, kw_only=True)
class Admitted:
    """The machine meets every requirement of the test."""


@dataclass(frozen=True, kw_only=True)
class Missing:
    """The first requirement the machine lacks: `name` is its lane (a backend, or `isa:<name>`) and `reason` says what
    is absent, in the words a skip reports."""

    name: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class Capabilities:
    """What this machine has, probed once: the targets of its GPUs and its CPU, and the CPU instruction sets."""

    targets: tuple[Target, ...]
    isas: frozenset[str]

    @classmethod
    @cache
    def detect(cls) -> Self:
        system = System.detect()
        try:
            cpu_targets = (system.cpu_target,)
        except HardwareError:
            cpu_targets = ()
        features, architecture = system.cpu.features, system.cpu.architecture
        if architecture in {"arm64", "aarch64"}:
            isas = {"neon"}
        else:
            isas = {
                isa for isa, flag in (("avx2", "avx2"), ("avx512", "avx512f"), ("amx", "amx_tile")) if flag in features
            }
        return cls(targets=(*system.targets, *cpu_targets), isas=frozenset(isas))

    @property
    def backends(self) -> frozenset[str]:
        lanes = (_VENDOR_BACKENDS.get(target.vendor) for target in self.targets)
        return frozenset(lane for lane in lanes if lane is not None)

    def missing(self, need: Requirement) -> Missing | None:
        """The first part of `need` this machine lacks, or None when it has all of it."""
        if need.backend and need.backend not in self.backends:
            return Missing(name=need.backend, reason=f"no {_BACKEND_NAMES[need.backend]} device")
        if need.isa and need.isa not in self.isas:
            return Missing(name=f"isa:{need.isa}", reason=f"no {need.isa.upper()}")
        targets = [target for target in self.targets if _fits(target, need)]
        if need.arch and not targets:
            return Missing(name=need.arch, reason=f"no {need.arch} device")
        if need.dtype and not any(Dtype(need.dtype) in target.storage for target in targets):
            return Missing(name=need.dtype, reason=f"no target stores {need.dtype}")
        if need.feature and not any(Feature(need.feature) in target.features for target in targets):
            return Missing(name=need.feature, reason=f"no target has {need.feature}")
        feature = _MEMORY_FEATURES.get(need.memory)
        if feature is not None and not any(feature in target.features for target in targets):
            return Missing(name=need.memory, reason=f"no target has {need.memory} memory")
        return None


def _fits(target: Target, need: Requirement) -> bool:
    return (not need.backend or _VENDOR_BACKENDS.get(target.vendor) == need.backend) and (
        not need.arch or target.arch == need.arch
    )


def admit(item: pytest.Item) -> Admitted | Missing:
    """Whether the machine meets what the test declares, by its `requires` marks and the device markers."""
    needs = [*requirements(item), *(Requirement(backend=name) for name in declared(item))]
    if not needs:
        return Admitted()
    capabilities = Capabilities.detect()
    for need in needs:
        if (missing := capabilities.missing(need)) is not None:
            return missing
    return Admitted()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require",
        default="",
        help="comma list of lanes that must run: a backend such as cuda, or isa:<name>; an unmet one fails",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark each test from its fixtures, its backend parameters and its `requires` marks, never from its name."""
    for item in items:
        fixtures = set(item.fixturenames) if isinstance(item, pytest.Function) else set()
        backends = {backend for name in fixtures if (backend := backend_of(name)) is not None}
        if isinstance(item, pytest.Function) and hasattr(item, "callspec"):
            backends |= {
                value
                for name in BACKEND_PARAMS
                if isinstance(value := item.callspec.params.get(name), str) and value in MARKED_BACKENDS
            }
        backends |= {requirement.backend for requirement in requirements(item) if requirement.backend}
        for backend in sorted(backends):
            item.add_marker(backend)
        if backends or _suite(item) in SUITES:
            item.add_marker("hardware")
    if os.environ.get("KRN_HARDWARE") != "1":
        skip = pytest.mark.skip(reason="set KRN_HARDWARE=1 to probe the host")
        for item in items:
            if "hardware" in item.keywords:
                item.add_marker(skip)


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a test whose requirement the machine lacks, or fail it when that lane was required by `--require`. Pytest's
    own skip marks run first, so a test already skipped by `KRN_HARDWARE` never probes the machine."""
    item.config.stash[_CURRENT] = item
    if isinstance(outcome := admit(item), Missing):
        required = {name for name in item.config.getoption("require").split(",") if name}
        if outcome.name in required:
            pytest.fail(f"required lane {outcome.name} has {outcome.reason}", pytrace=False)
        pytest.skip(outcome.reason)


def pytest_fixture_setup(fixturedef: pytest.FixtureDef, request: pytest.FixtureRequest) -> None:
    """Guard a device fixture however it is requested: never initialize an accelerator unreserved, and fail a test that
    reaches one without declaring its backend, since collection cannot see a dynamic request."""
    item = request.config.stash[_CURRENT]
    if (backend := backend_of(fixturedef.argname)) is None:
        return
    if backend not in declared(item):
        pytest.fail(f"device fixture '{fixturedef.argname}' reached without a requires mark", pytrace=False)
    if os.environ.get("KRN_HARDWARE") != "1":
        pytest.skip("set KRN_HARDWARE=1 for device execution")
