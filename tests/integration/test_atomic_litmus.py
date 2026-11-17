"""Litmus shapes of relaxed atomics with and without fences, across blocks, on every device `krn.devices()` lists.

Each trial is a pair or quadruple of blocks that race on one or two cells. Every shared access is a relaxed atomic
(`atomic.exch` for a store, `atomic.or_` with zero for a load), so the only orderings are the `thread.fence_*` calls of
each shape. A trial's blocks wait at a bounded start gate (1024 polls, then they go on alone), so their accesses overlap
as often as the device lets them. Each launch records every trial's outcome, and a run passes only when every observed
outcome is in the allowed set of its shape: the forbidden count is exactly zero.

A litmus test can show a forbidden outcome but cannot prove its absence, so a zero count is evidence only for the
trials run. A device that refuses a shape by name counts it as not run (tests.helpers.named_refusals), and a test that
no device could run is skipped."""

from collections import Counter
from collections.abc import Callable
from itertools import product

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, atomic, block, kernel, thread
from krn import types as T
from krn.runtime.api import Device
from tests.helpers.named_refusals import ran

TRIALS = 4096
LAUNCHES = 3
THREADS = 32  # one warp or simdgroup per block; only thread 0 of each block takes part
SENTINEL = 99  # a trial that no thread wrote keeps this value, which is outside every allowed set

# The modification orders of two writes of 1 and 2 to one cell after its initial 0, as the rank of each value.
ORDERS = ({0: 0, 1: 1, 2: 2}, {0: 0, 2: 1, 1: 2})
MESSAGE_ALLOWED = frozenset({0, 1, 3})  # outcome 2 * flag + data: flag 1 with data 0 (code 2) is forbidden
BUFFERING_ALLOWED = frozenset({(0, 1), (1, 0), (1, 1)})  # (seen y, seen x): both zero is forbidden
READ_READ_ALLOWED = frozenset((a, b) for a, b in product(range(3), repeat=2) if a <= b)  # reads never run backward
TWO_READERS_ALLOWED = frozenset(
    (3 * a1 + a2, 3 * c1 + c2)
    for a1, a2, c1, c2 in product(range(3), repeat=4)
    if any(order[a1] <= order[a2] and order[c1] <= order[c2] for order in ORDERS)
)


@kernel
def gate(arrivals: Vector[T.u32], trial: T.u32, size: T.u32) -> None:
    atomic.add(arrivals, trial, 1)
    waited = T.u32(0)
    while atomic.or_(arrivals, trial, 0) < size and waited < 1024:
        waited += 1


@kernel
def message_passing(data: Vector[T.u32], flag: Vector[T.u32], arrivals: Vector[T.u32], outcome: Vector[T.u32]) -> None:
    b = block.index().x
    n = data.shape[0]
    trial = b % n
    if thread.index().x == 0:
        gate(arrivals, trial, 2)
        if (b // n + trial) % 2 == 0:
            atomic.exch(data, trial, 1)
            thread.fence_acq_rel_device()
            atomic.exch(flag, trial, 1)
        else:
            seen = atomic.or_(flag, trial, 0)
            thread.fence_acq_rel_device()
            read = atomic.or_(data, trial, 0)
            outcome[trial] = 2 * seen + read


@kernel
def store_buffering(
    x: Vector[T.u32], y: Vector[T.u32], arrivals: Vector[T.u32], seen_x: Vector[T.u32], seen_y: Vector[T.u32]
) -> None:
    b = block.index().x
    n = x.shape[0]
    trial = b % n
    if thread.index().x == 0:
        gate(arrivals, trial, 2)
        if (b // n + trial) % 2 == 0:
            atomic.exch(x, trial, 1)
            thread.fence_device()
            seen_y[trial] = atomic.or_(y, trial, 0)
        else:
            atomic.exch(y, trial, 1)
            thread.fence_device()
            seen_x[trial] = atomic.or_(x, trial, 0)


@kernel
def read_read(x: Vector[T.u32], arrivals: Vector[T.u32], first: Vector[T.u32], second: Vector[T.u32]) -> None:
    b = block.index().x
    n = x.shape[0]
    trial = b % n
    if thread.index().x == 0:
        gate(arrivals, trial, 2)
        if (b // n + trial) % 2 == 0:
            atomic.exch(x, trial, 1)
            atomic.exch(x, trial, 2)
        else:
            first[trial] = atomic.or_(x, trial, 0)
            second[trial] = atomic.or_(x, trial, 0)


@kernel
def two_readers(x: Vector[T.u32], arrivals: Vector[T.u32], reader_a: Vector[T.u32], reader_b: Vector[T.u32]) -> None:
    b = block.index().x
    n = x.shape[0]
    trial = b % n
    role = (b // n + trial) % 4
    if thread.index().x == 0:
        gate(arrivals, trial, 4)
        if role == 0:
            atomic.exch(x, trial, 1)
        if role == 1:
            atomic.exch(x, trial, 2)
        if role == 2:
            a1 = atomic.or_(x, trial, 0)
            a2 = atomic.or_(x, trial, 0)
            reader_a[trial] = 3 * a1 + a2
        if role == 3:
            c1 = atomic.or_(x, trial, 0)
            c2 = atomic.or_(x, trial, 0)
            reader_b[trial] = 3 * c1 + c2


def observe(device: Device, outcomes: Callable[[Device], Counter]) -> Counter | None:
    """The outcomes of LAUNCHES launches of one shape on `device`, or None when the device refuses the shape by name."""
    counts: Counter = Counter()

    def run() -> None:
        for _ in range(LAUNCHES):
            counts.update(outcomes(device))

    return counts if ran(device, run) else None


def message_passing_outcomes(device: Device) -> Counter:
    data, flag = np.zeros(TRIALS, np.uint32), np.zeros(TRIALS, np.uint32)
    arrivals, outcome = np.zeros(TRIALS, np.uint32), np.full(TRIALS, SENTINEL, np.uint32)
    message_passing[device](data, flag, arrivals, outcome, launch=Blocks(2 * TRIALS, threads=THREADS))
    return Counter(outcome.tolist())


def store_buffering_outcomes(device: Device) -> Counter:
    x, y = np.zeros(TRIALS, np.uint32), np.zeros(TRIALS, np.uint32)
    arrivals = np.zeros(TRIALS, np.uint32)
    seen_x, seen_y = np.full(TRIALS, SENTINEL, np.uint32), np.full(TRIALS, SENTINEL, np.uint32)
    store_buffering[device](x, y, arrivals, seen_x, seen_y, launch=Blocks(2 * TRIALS, threads=THREADS))
    return Counter(zip(seen_y.tolist(), seen_x.tolist(), strict=True))


def read_read_outcomes(device: Device) -> Counter:
    x, arrivals = np.zeros(TRIALS, np.uint32), np.zeros(TRIALS, np.uint32)
    first, second = np.full(TRIALS, SENTINEL, np.uint32), np.full(TRIALS, SENTINEL, np.uint32)
    read_read[device](x, arrivals, first, second, launch=Blocks(2 * TRIALS, threads=THREADS))
    return Counter(zip(first.tolist(), second.tolist(), strict=True))


def two_readers_outcomes(device: Device) -> Counter:
    x, arrivals = np.zeros(TRIALS, np.uint32), np.zeros(TRIALS, np.uint32)
    reader_a, reader_b = np.full(TRIALS, SENTINEL, np.uint32), np.full(TRIALS, SENTINEL, np.uint32)
    two_readers[device](x, arrivals, reader_a, reader_b, launch=Blocks(4 * TRIALS, threads=THREADS))
    return Counter(zip(reader_a.tolist(), reader_b.tolist(), strict=True))


def assert_only_allowed(counts: Counter, allowed: frozenset, device: Device, shape: str) -> None:
    """Every observed outcome is allowed and every trial of every launch was recorded."""
    forbidden = {outcome: count for outcome, count in counts.items() if outcome not in allowed}
    assert not forbidden, f"{shape} on {device.target.arch}: forbidden outcomes {forbidden}"
    total = sum(counts.values())
    assert total == LAUNCHES * TRIALS, f"{shape} on {device.target.arch}: {total} trials"


def test_message_passing_with_fences_never_reads_the_flag_without_the_payload_on_every_device() -> None:
    ran_on = []
    for device in krn.devices():
        counts = observe(device, message_passing_outcomes)
        if counts is None:
            continue
        ran_on.append(device)
        assert_only_allowed(counts, MESSAGE_ALLOWED, device, "message passing")
        assert any(code >= 2 for code in counts), (
            f"no reader saw the flag on {device.target.arch}: the check read nothing"
        )
    if not ran_on:
        pytest.skip("every device refuses message passing by name")


def test_store_buffering_with_seq_cst_fences_never_reads_both_zero_on_every_device() -> None:
    ran_on = []
    for device in krn.devices():
        counts = observe(device, store_buffering_outcomes)
        if counts is None:
            continue
        ran_on.append(device)
        assert_only_allowed(counts, BUFFERING_ALLOWED, device, "store buffering")
        assert len(counts) >= 2, f"one outcome only on {device.target.arch}: {counts}"
    if not ran_on:
        pytest.skip("every device refuses store buffering by name")


def test_a_single_writer_is_read_back_in_coherence_order_on_every_device() -> None:
    ran_on = []
    for device in krn.devices():
        counts = observe(device, read_read_outcomes)
        if counts is None:
            continue
        ran_on.append(device)
        assert_only_allowed(counts, READ_READ_ALLOWED, device, "read-read coherence")
        assert any(second > 0 for _, second in counts), f"no reader saw the writes on {device.target.arch}"
    if not ran_on:
        pytest.skip("every device refuses read-read coherence by name")


def test_two_readers_agree_on_the_order_of_two_writes_to_one_cell_on_every_device() -> None:
    ran_on = []
    for device in krn.devices():
        counts = observe(device, two_readers_outcomes)
        if counts is None:
            continue
        ran_on.append(device)
        assert_only_allowed(counts, TWO_READERS_ALLOWED, device, "two readers of two writes")
        assert any(a or c for a, c in counts), f"no reader saw a write on {device.target.arch}"
    if not ran_on:
        pytest.skip("every device refuses two readers by name")
