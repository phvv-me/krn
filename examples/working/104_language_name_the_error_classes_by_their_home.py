"""Compiler errors are public in krn.errors, and a refusal keeps its feature, target, reason and alternative

`CaptureError`, `TargetError`, `SettingError`, `PrecisionWarning`, `PerformanceWarning` and `Span` are defined in
`krn.errors`, the one public home, and the compiler imports them from there: `krn.compiler.errors` no longer exists. A
target refusal names what the hardware lacks in the message and on the object, so a caller reads the feature, the
target, the reason and the alternative without parsing text. The same kernel is refused at capture for a target that
lacks clusters, and refused by name on each device this machine runs, before any device work; the kernel that scales
its input runs on every device. A kernel that calls a name nobody defined raises `UnknownName`, which holds the name.

Milestone: 1
Topics: krn.errors as the public home, error class identity, target refusals and their fields, setting refusals
Needs: 300_diagnostics_render_a_useful_failure
"""

import importlib
import logging

import numpy as np

import krn
from krn import cluster, debug, grid, host, items, kernel, targets
from krn import types as T
from krn.debug import capture
from krn.errors import (
    AccessError,
    BackendUnavailable,
    CaptureError,
    DeviceError,
    DeviceLookupError,
    DiagnosticsLostError,
    HardwareError,
    KernelError,
    KernelErrorGroup,
    LaunchOrigin,
    OwnershipError,
    PerformanceWarning,
    PlacementError,
    PrecisionWarning,
    ProbeError,
    QuarantinedError,
    SettingError,
    Span,
    StaleDeviceError,
    StreamOwnerError,
    TargetError,
    UnknownName,
)

log = logging.getLogger("104_language_name_the_error_classes_by_their_home")
RTX_4090 = targets.Target.of("sm_89")
MISSING = debug.from_text(
    """
    from krn import items, kernel
    from krn import types as T


    @kernel
    def unknown(x: T.vf32, out: T.vf32) -> None:
        for i in items(x):
            out[i] = missing_helper(x[i])
    """,
    "missing_name",
)


@kernel
def barrier_clusters(x: T.vf32, out: T.vf32) -> None:
    i = grid.thread_rank()
    cluster.sync()
    out[i] = x[i]


@kernel
def scale(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] * 2.0


def check_refusal(error: TargetError, target: str) -> None:
    """The refusal names the feature, the target, the reason and the alternative, in its fields and in its text."""
    assert error.feature == "cluster.sync" and error.target == target, (error.feature, error.target)
    assert error.reason and error.instead, error
    for fragment in (error.feature, target, error.reason, error.instead):
        assert fragment in str(error), (fragment, str(error))


def refused_on(device: host.Device) -> TargetError:
    """The TargetError that a launch of `barrier_clusters` raises on this device, before any device work runs."""
    with device:
        x = krn.tensor(np.arange(4, dtype=np.float32))
        out = krn.zeros(4, dtype=T.f32)
        try:
            barrier_clusters(x, out)
            device.sync()
        except TargetError as error:
            return error
        else:
            raise AssertionError("expected TargetError")


def main() -> None:
    named = (
        AccessError,
        BackendUnavailable,
        CaptureError,
        DeviceError,
        DeviceLookupError,
        DiagnosticsLostError,
        HardwareError,
        KernelError,
        KernelErrorGroup,
        LaunchOrigin,
        OwnershipError,
        PerformanceWarning,
        PlacementError,
        PrecisionWarning,
        ProbeError,
        QuarantinedError,
        SettingError,
        Span,
        StaleDeviceError,
        StreamOwnerError,
        TargetError,
        UnknownName,
    )
    for cls in named:
        assert cls.__module__ == "krn.errors", (cls, cls.__module__)
    log.info("[inspect] %d classes name krn.errors as their home", len(named))
    assert issubclass(PrecisionWarning, UserWarning) and issubclass(PerformanceWarning, UserWarning)
    assert krn.PrecisionWarning is PrecisionWarning and krn.PerformanceWarning is PerformanceWarning
    try:
        importlib.import_module("krn.compiler.errors")
    except ModuleNotFoundError as error:
        log.info("[inspect] krn.compiler.errors is gone: %s", error)
    else:
        raise AssertionError("krn.compiler.errors still imports")

    try:
        capture(barrier_clusters, target=RTX_4090)
    except TargetError as error:
        check_refusal(error, "sm_89")
        log.info("[capture] %s", str(error).splitlines()[0])
    else:
        raise AssertionError("expected TargetError for sm_89")

    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            if targets.Feature.CLUSTERS in device.target.features:
                log.info("%s has thread block clusters, so cluster.sync is not refused there", level)
            else:
                error = refused_on(device)
                check_refusal(error, device.target.arch)
                assert isinstance(error, CaptureError) and type(error).__module__ == "krn.errors"
                log.info("%s refused by name, before any device work: %s", level, str(error).splitlines()[0])

            x = krn.tensor(np.arange(4, dtype=np.float32))
            out = krn.zeros(4, dtype=T.f32)
            try:
                MISSING.unknown(x, out)
            except UnknownName as error:
                assert error.name == "missing_helper", error
                log.info("%s a name nobody defined: %s", level, str(error).splitlines()[0])
            else:
                raise AssertionError("expected UnknownName")
            scale(x, out)
            device.sync()
            np.testing.assert_array_equal(out.numpy(), 2 * np.arange(4, dtype=np.float32))
            log.info("%s the kernel that scales its input runs: %s", level, out.numpy().tolist())

    try:
        with krn.configure(**{"errors.capacity": 0}):
            pass
    except SettingError as error:
        assert "errors.capacity" in str(error), str(error)
        log.info("[inspect] a setting refusal is a SettingError from krn.errors: %s", str(error))
    else:
        raise AssertionError("expected SettingError")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
