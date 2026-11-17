"""warp.sum lowers the same whichever module a process imports first. Each order runs in its own interpreter and sums
32-bit integers through the public API on every device `krn.devices()` lists. A device with a 32-lane warp must return
the NumPy sums; the CPU's one-lane warp refuses warp.sum by name, as `test_cpu_warp.py` expects. Every order must give
the same record for each device, so a registry that depended on import order would show up as a different sum or a
different refusal."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import krn

BLOCKS = 4
ORDERS = ("krn", "krn.math", "krn.frontend.groups.warp")

CHILD = """
import importlib
import json
import sys

import numpy as np

importlib.import_module(sys.argv[1])

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import TargetError

BLOCKS = {blocks}


@kernel
def total_i32(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def total_u32(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


result = {{}}
for device in krn.devices():
    width = device.target.warp_size
    threads = width * 2
    values = np.arange(BLOCKS * threads, dtype=np.int32)
    try:
        signed = np.zeros_like(values)
        total_i32[device](values, signed, launch=Blocks(BLOCKS, threads=threads))
        unsigned = np.zeros(values.shape, dtype=np.uint32)
        total_u32[device](values.astype(np.uint32), unsigned, launch=Blocks(BLOCKS, threads=threads))
        record = {{"sums": [signed.tolist(), unsigned.tolist()]}}
    except TargetError as error:
        record = {{"refused": str(error).split("error: ", 1)[-1]}}
    result[str(device.target.arch)] = record
print(json.dumps(result))
"""


type Record = dict[str, list[list[int]] | str]


def _sums(values: np.ndarray, width: int) -> np.ndarray:
    rows = values.reshape(-1, width)
    return np.broadcast_to(rows.sum(axis=1, keepdims=True), rows.shape).reshape(-1)


def _run(order: str, script: Path) -> dict[str, Record]:
    completed = subprocess.run([sys.executable, str(script), order], capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, f"{order} exited {completed.returncode}:\n{completed.stderr[-4000:]}"
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Record]]:
    script = tmp_path_factory.mktemp("registry_order") / "child.py"
    script.write_text(CHILD.format(blocks=BLOCKS))
    return {order: _run(order, script) for order in ORDERS}


def test_warp_sum_matches_numpy_or_refuses_by_name_in_every_import_order(
    results: dict[str, dict[str, Record]],
) -> None:
    for device in krn.devices():
        arch = str(device.target.arch)
        width = device.target.warp_size
        for order in ORDERS:
            record = results[order][arch]
            if width == 1:
                assert "refused" in record, f"{order} on {arch} ran warp.sum on a one-lane warp"
                assert "warp.sum" in record["refused"] and "Instead" in record["refused"], record
                continue
            values = np.arange(BLOCKS * width * 2, dtype=np.int32)
            expected = _sums(values, width).tolist()
            assert record == {"sums": [expected, expected]}, f"{order} on {arch}"


def test_warp_sum_record_is_the_same_in_every_import_order(
    results: dict[str, dict[str, Record]],
) -> None:
    first, *rest = ORDERS
    for order in rest:
        assert results[order] == results[first], f"{order} differs from {first}"
