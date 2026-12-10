"""Correctness folder A1 in krn: one item per pattern adds one to the bin of its low byte with an atomic add, into u32,
float16 and bfloat16 bins. The bins collide across blocks, so the adds contend. A CPU backend that has no atomics yet
refuses the kernel by name: that item is skipped as unsupported, and any other refusal fails."""

import numpy as np
import pytest
from kbench import setup

import krn
from krn import Vector, atomic, items, kernel
from krn import types as T
from krn.errors import TargetError


@kernel
def histogram(codes: Vector[T.u16], counts: Vector[T.u32], halves: Vector[T.f16], brains: Vector[T.bf16]) -> None:
    for i in items(codes):
        bin = codes[i] & 0xFF
        atomic.add(counts, bin, 1)
        atomic.add(halves, bin, 1.0)
        atomic.add(brains, bin, 1.0)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        source = krn.tensor(codes, device=device)

        def counted(source):
            """The bins zeroed inside each call, since the atomic adds accumulate into them (`empty` leaves them
            uninitialized), so no call adds into an earlier call's."""
            bins = tuple(krn.zeros(256, dtype=kind, device=device) for kind in (T.u32, T.f16, T.bf16))
            histogram(source, *bins)
            return bins

        try:
            bins = bench(counted)(source)
        except TargetError as error:
            if "cpu backend" not in str(error) or "atomic" not in str(error):
                raise
            pytest.skip(f"unsupported on {device.target.arch}: the CPU backend has no atomics yet")
        columns = [np.asarray(column.numpy(), np.float64) for column in bins]
        data.check(np.stack(columns, axis=1))
