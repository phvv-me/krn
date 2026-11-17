"""Apple debugging and profiling, each row run on the Metal device: a profile of a returning kernel records its launch
and its GPU time, and its output allocation as a span of its own; capture of an unannotated kernel without a rank names
what to pass; and the forms Metal refuses (a value returned from a `-> None` kernel, a breakpoint) are refused
at their own line."""

from pathlib import Path
from typing import cast

import numpy as np
import pytest

import krn
from krn import Items
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError, TargetError
from krn.frontend.kernel import Kernel
from krn.profile import Profiler, span
from tests.kernels import apple_debug as kernels

SOURCE = Path(kernels.__file__)
# The decorator returns an unannotated kernel as its plain function, which the checker cannot tell from a Kernel; at
# runtime it is the Kernel that capture takes.
UNTYPED = cast(Kernel, kernels.untyped_hash)


def marked_line(marker: str) -> int:
    return next(n for n, text in enumerate(SOURCE.read_text().splitlines(), 1) if marker in text)


def test_metal_a_profile_records_the_launch_its_gpu_time_and_its_output_allocation(device) -> None:
    x = krn.tensor(np.arange(1 << 16, dtype=np.float32), device=device)
    kernels.doubled(x)
    device.sync()
    with Profiler() as session:
        with span("launch"):
            kernels.doubled(x)
        device.sync()
    profile = session.result()
    assert [launch.name for launch in profile.launch_spans] == ["doubled"]
    assert [record.name for record in profile.kernels] == ["doubled"]
    assert profile.kernels[0].external_id == profile.launch_spans[0].external_id
    assert profile.kernels[0].duration_ns > 0
    assert any(region.name.endswith("allocate doubled outputs") for region in profile.summaries)


def test_metal_capture_of_an_untyped_kernel_without_a_rank_names_what_to_pass(device) -> None:
    with pytest.raises(CaptureError, match="ranks="):
        capture(UNTYPED, dtypes={"x": T.u32}, target=device.target)


def test_metal_a_value_returned_from_a_kernel_annotated_none_is_refused_at_its_return(device) -> None:
    x = krn.tensor(np.arange(4, dtype=np.float32), device=device)
    with pytest.raises(CaptureError, match="`none_returns_array` is annotated `-> None`") as refused:
        kernels.none_returns_array[device](x, launch=Items(4))
    assert refused.value.span is not None and refused.value.span.line == marked_line("NONE-RETURN")


def test_metal_a_breakpoint_is_refused_at_its_line_with_python_and_xcode_remedies(device, monkeypatch) -> None:
    if not device.target.arch.startswith("apple"):
        pytest.skip("Metal refuses a breakpoint in a kernel; CUDA refuses it only without an attached debugger")
    monkeypatch.delenv("PYTHONBREAKPOINT")
    x = krn.tensor(np.arange(4, dtype=np.float32), device=device)
    out = krn.empty(4, dtype=T.f32, device=device)
    with pytest.raises(TargetError, match="breakpoint\\(\\) in breaks is not available on apple") as refused:
        kernels.breaks[device](x, out, launch=Items(4))
    assert refused.value.span is not None and refused.value.span.line == marked_line("BREAK-LINE")
    assert "PYTHONBREAKPOINT=0" in str(refused.value) and "Xcode's GPU debugger" in str(refused.value)
