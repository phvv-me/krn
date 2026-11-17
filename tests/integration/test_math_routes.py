"""Strict `krn.math` routes on every target the tables know: a call is admitted where its catalog row lowers, and a
refused call names the operation the user called, the target and the way out. Capture is the public path that decides
a route, so these run on every target, device or not."""

import numpy as np
import pytest

from krn import Vector, items, kernel, math
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError
from krn.facts import catalog
from krn.facts.targets import AMD, CPU, NV, Apple, Intel, Target, all_targets


@kernel
def exp_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def sqrt_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def sqrt_f64(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def fma_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fma(x[i], x[i], x[i])


SAMPLES = (np.zeros(4, np.float32), np.zeros(4, np.float32))
SAMPLES_F64 = (np.zeros(4, np.float64), np.zeros(4, np.float64))


def _routed(target: Target) -> bool:
    return isinstance(target, NV | Apple | CPU)  # exp has a C-library row on every CPU target; AMD and Intel have none


def test_exp_without_a_route_names_the_call_on_every_target() -> None:
    for target in all_targets():
        if _routed(target):
            capture(exp_each, *SAMPLES, target=target)
            continue
        with pytest.raises(TargetError, match=rf"exp is not available on {target.arch}") as refused:
            capture(exp_each, *SAMPLES, target=target)
        assert "Instead:" in str(refused.value), str(refused.value)


def test_sqrt_f32_has_a_route_on_every_target_and_f64_is_refused_where_no_route_exists() -> None:
    for target in all_targets():
        capture(sqrt_each, *SAMPLES, target=target)
        if isinstance(target, CPU):
            capture(sqrt_f64, *SAMPLES_F64, target=target)  # the host's native llvm.sqrt for f32 and f64
        if _routed(target) or not isinstance(target, AMD | Intel):
            continue
        with pytest.raises(TargetError, match=rf"sqrt is not available on {target.arch}") as refused:
            capture(sqrt_f64, *SAMPLES_F64, target=target)
        assert "Instead:" in str(refused.value), str(refused.value)


def test_exp_names_the_inner_operation_it_needs_on_targets_without_a_route() -> None:
    for target in all_targets():
        if _routed(target):
            continue
        with pytest.raises(TargetError) as refused:
            capture(exp_each, *SAMPLES, target=target)
        message = str(refused.value)
        assert f"exp is not available on {target.arch}: exp2 has no portable form" in message, message
        assert "which exp needs" in message, message


def test_fma_is_admitted_exactly_where_its_catalog_row_lowers_it() -> None:
    row = catalog.BY_NAME["fma"]
    for target in all_targets():
        if row.lowers(target):
            capture(fma_each, *SAMPLES, target=target)
        else:
            with pytest.raises(TargetError, match=f"fma is not available on {target.arch}"):
                capture(fma_each, *SAMPLES, target=target)
