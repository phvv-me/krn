"""Grouped device errors on every device `krn.devices()` lists: one launch whose lanes fail with two exception classes
is split by two `except*` clauses, a class no clause names escapes as its own group, and lanes with distinct arguments
are distinct members."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from krn.errors import DiagnosticsLostError, KernelErrorGroup

LANES = 300


@kernel
def two_classes(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] == 0.0:
            raise ValueError("zero input")
        if x[i] < 0.0:
            raise IndexError("negative index")
        y[i] = 20.0


@kernel
def wrap_zero(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero input")
            y[i] = 1.0 / x[i]
        except ValueError as error:
            raise RuntimeError("zero input wrapped") from error


@kernel
def finally_fails(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero input")
            y[i] = 1.0 / x[i]
        finally:
            if x[i] == 0.0:
                raise IndexError("cleanup failed")


@kernel
def negatives(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        y[i] = 20.0


def test_two_classes_in_one_launch_are_split_by_two_except_star_clauses_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[1], x[5] = 0.0, -1.0
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        seen: dict[str, list[str]] = {}
        try:
            two_classes(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        except* ValueError as group:
            seen["ValueError"] = sorted(str(member) for member in group.exceptions)
        except* IndexError as group:
            seen["IndexError"] = sorted(str(member) for member in group.exceptions)
        assert seen == {"ValueError": ["zero input"], "IndexError": ["negative index"]}, str(device)


def test_a_class_no_clause_names_escapes_as_its_own_group_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[1], x[5] = 0.0, -1.0
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with pytest.raises(ExceptionGroup) as caught:
            try:
                two_classes(krn.tensor(x, device=device), y, launch=Items(LANES))
                device.sync()
            except* ValueError:
                pass
        assert [type(member) for member in caught.value.exceptions] == [IndexError], str(device)
        assert [str(member) for member in caught.value.exceptions] == ["negative index"], str(device)


def test_three_lanes_with_distinct_arguments_are_three_members_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[[2, 40, 99]] = [-2.0, -3.0, -4.0]
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with pytest.raises(KernelErrorGroup) as caught:
            negatives(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        assert caught.value.total_observed == 3, str(device)
        assert sorted(str(member) for member in caught.value.exceptions) == [
            "negative input -2",
            "negative input -3",
            "negative input -4",
        ], str(device)


@pytest.mark.xfail(strict=True, reason="waits for the IL: exception regions (Try) are not built yet")
def test_a_handler_that_raises_from_the_caught_error_chains_it_as_the_cause_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[7] = 0.0
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with pytest.raises(RuntimeError, match="zero input wrapped") as caught:
            wrap_zero(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        assert type(caught.value.__cause__) is ValueError, str(device)
        assert str(caught.value.__cause__) == "zero input", str(device)


def test_an_error_in_finally_replaces_the_body_error_and_carries_it_as_context_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[7] = 0.0
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with pytest.raises(IndexError, match="cleanup failed") as caught:
            finally_fails(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        assert type(caught.value.__context__) is ValueError, str(device)
        assert str(caught.value.__context__) == "zero input", str(device)


def test_a_full_failure_buffer_reports_the_lost_count_beside_one_retained_error_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[[2, 40, 99]] = [-2.0, -3.0, -4.0]
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with krn.configure(**{"errors.capacity": 1}), pytest.raises(KernelErrorGroup) as caught:
            negatives(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        assert caught.value.total_observed == 3, str(device)
        assert sorted(type(member).__name__ for member in caught.value.exceptions) == [
            "DiagnosticsLostError",
            "ValueError",
        ], str(device)
        lost = next(member for member in caught.value.exceptions if isinstance(member, DiagnosticsLostError))
        assert lost.lost == 2 and lost.capacity == 1, str(device)
