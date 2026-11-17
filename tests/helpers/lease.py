"""Hold the locks of one hardware run across its test loop: a DeviceLock on each GPU its selected tests use, and
Mainboard's card lease across the CUDA tests, so jobs queued on one card take turns."""

import logging
import os
import time
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from krn._internals.device_locks import DeviceLock, DeviceLocked
from krn.hw.devices.base import short_hostname
from krn.hw.enums import Vendor
from krn.hw.system import System

try:
    from mainboard.trials import Busy, CardLease
except ImportError:
    MAINBOARD = False
else:
    MAINBOARD = True

LOG = logging.getLogger(__name__)
WAIT_S = 7200.0
POLL_S = 5.0
REPORT_S = 60.0
GPU_VENDORS = {"cuda": Vendor.NV, "metal": Vendor.APPLE}  # Intel and AMD execution stays pending, so unlocked here


def hold(
    card: str,
    *,
    wait_s: float = WAIT_S,
    poll_s: float = POLL_S,
    home: Path | None = None,
    report: Callable[[str], object] = LOG.warning,
) -> CardLease:
    """Take `card`'s lease, retrying while a live session holds it, and raise `Busy` once `wait_s` has passed.

    The wait runs in the session's hook, outside every test's own timeout, so a queued job may wait for hours.
    report: receives the wait message once a minute, where a job's log can read it.
    """
    started = time.monotonic()
    reported = -REPORT_S
    while True:
        try:
            return CardLease.acquire(card, home=home)
        except Busy as busy:
            waited = time.monotonic() - started
            if waited >= wait_s:
                raise
            if waited - reported >= REPORT_S:
                report(f"waiting for the card lease held by pid {busy.pid} ({waited:.0f} s)")
                reported = waited
            time.sleep(poll_s)


def _card(collect_only: bool, needs_card: bool) -> str | None:
    """The UUID of the first visible NVIDIA card, the one the `gpu` fixture opens, for a hardware run with a card test.

    Collection takes no lease, and a host without a visible NVIDIA card leaves the fixture to skip as it does today.
    """
    if os.environ.get("KRN_HARDWARE") != "1" or collect_only or not needs_card:
        return None
    return next((gpu.uuid for gpu in System.detect().visible_adapters if gpu.vendor == Vendor.NV and gpu.uuid), None)


def _devices(collect_only: bool, backends: set[str]) -> list[str]:
    """`host:index` for the first visible GPU of each vendor the selected tests use, the card its fixture opens.

    The index is the probe's own enumeration number, the physical one, so a card that CUDA_VISIBLE_DEVICES masks keeps
    its own lock. Collection and a run without KRN_HARDWARE take none.
    """
    if os.environ.get("KRN_HARDWARE") != "1" or collect_only:
        return []
    host = short_hostname()
    adapters = System.detect().visible_adapters
    names: list[str] = []
    for backend in sorted(backends & GPU_VENDORS.keys()):
        if gpu := next((adapter for adapter in adapters if adapter.vendor == GPU_VENDORS[backend]), None):
            names.append(f"{host}:{gpu.index}")
    return names


@contextmanager
def _lease(card: str, write: Callable[[str], object]) -> Generator[None]:
    """Hold Mainboard's lease on `card` for the `with` block; a live holder is a usage error that names its process."""
    if not MAINBOARD:
        raise pytest.UsageError(
            "CUDA hardware tests take Mainboard's card lease; run them through mb run --env krn krn-hardware"
        )
    started = time.monotonic()
    try:
        lease = hold(card, report=write)
    except Busy as busy:
        raise pytest.UsageError(str(busy)) from busy
    write(f"card lease {card} acquired after {time.monotonic() - started:.0f} s")
    try:
        yield
    finally:
        lease.release()


@contextmanager
def _held(collect_only: bool, backends: set[str], write: Callable[[str], object]) -> Generator[None]:
    """Take the card's lease, then the device locks, for the `with` block. A busy device is a usage error, and whatever
    was taken before it is released with it."""
    with ExitStack() as held:
        try:
            if (card := _card(collect_only, "cuda" in backends)) is not None:
                held.enter_context(_lease(card, write))
            for device in _devices(collect_only, backends):
                held.enter_context(DeviceLock(device))
        except DeviceLocked as refused:
            raise pytest.UsageError(str(refused)) from refused
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtestloop(session: pytest.Session) -> Generator[None]:
    """Hold the device locks of the selected GPUs, and the card's lease when a selected test needs that card, across the
    whole test loop.

    A module-level hook: pytest registers a `pytest_plugins` module's functions, not a class instance's methods.
    """
    backends = {name for item in session.items for name in GPU_VENDORS if item.get_closest_marker(name)}
    with _held(session.config.option.collectonly, backends, session.config.get_terminal_writer().line):
        return (yield)
