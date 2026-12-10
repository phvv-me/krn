"""A failed launch is delivered with the line that launched it, on every device: two failing launches from two lines
arrive as one group whose members each name their own line, one failing launch arrives unwrapped, and a failure awaited
inside an `asyncio.TaskGroup` is caught by `except*` with its note."""

import asyncio
import inspect

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def divide_by(x: Vector[T.i32], d: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = x[i] // d[0]


def _launch_note(line: int) -> str:
    return f"launched at {__file__}:{line} "


async def _settle(device: krn.host.Device) -> None:
    await device.record()


async def _await_in_group(device: krn.host.Device) -> list[str]:
    caught: list[str] = []
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(_settle(device))
    except* ZeroDivisionError as failures:
        caught.extend(" ".join(leaf.__notes__) for leaf in failures.exceptions)
    return caught


def test_two_failing_launches_arrive_as_a_group_naming_both_launch_lines_on_every_device() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(np.array([4, 5, 6], np.int32), device=device)
            zero = krn.tensor(np.array([0], np.int32), device=device)
            first, second = krn.empty(3, dtype=T.i32, device=device), krn.empty(3, dtype=T.i32, device=device)
            frame = inspect.currentframe()
            assert frame is not None
            first_line = frame.f_lineno + 1
            divide_by(x, zero, first)
            frame = inspect.currentframe()
            assert frame is not None
            second_line = frame.f_lineno + 1
            divide_by(x, zero, second)
            with pytest.raises(ExceptionGroup, match="2 launches failed") as failed:
                device.sync()
            notes = [" ".join(member.__notes__) for member in failed.value.exceptions]
            assert len(notes) == 2 and _launch_note(first_line) in notes[0] and _launch_note(second_line) in notes[1]


def test_one_failing_launch_arrives_unwrapped_with_its_launch_line_on_every_device() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(np.array([4], np.int32), device=device)
            zero = krn.tensor(np.array([0], np.int32), device=device)
            out = krn.empty(1, dtype=T.i32, device=device)
            frame = inspect.currentframe()
            assert frame is not None
            line = frame.f_lineno + 1
            divide_by(x, zero, out)
            with pytest.raises(ZeroDivisionError) as failed:
                device.sync()
            assert _launch_note(line) in " ".join(failed.value.__notes__)


def test_a_failure_awaited_inside_a_task_group_is_caught_by_except_star_with_its_note_on_every_device() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(np.array([4, 5, 6], np.int32), device=device)
            zero = krn.tensor(np.array([0], np.int32), device=device)
            out = krn.empty(3, dtype=T.i32, device=device)
            frame = inspect.currentframe()
            assert frame is not None
            line = frame.f_lineno + 1
            divide_by(x, zero, out)
            caught = asyncio.run(_await_in_group(device))
            assert len(caught) == 1 and _launch_note(line) in caught[0], str(device.target.arch)
