from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter_ns

from kbench.marker import preparation

import krn
from krn.la.sparse import bsr, coo, csr, ell


@preparation
def packed_type(matrix):
    """Keep the source precision for values in every compressed layout."""
    return {"float16": krn.T.f16, "bfloat16": krn.T.bf16, "float32": krn.T.f32}[matrix.dtype.name]


@preparation
def check_output(data, result):
    expected = data.inputs[0].dtype
    if result.dtype != expected:
        raise ValueError(f"Expected {expected} output, got {result.dtype}")
    data.check(result)


@preparation
@contextmanager
def schedule(data):
    """Keep the checked call's decision and actual attempts without host paths or timings."""
    with krn.trace() as run:
        yield
    choice = run.decision()
    data.check_schedule = {
        "decision": asdict(choice),
        "schedule_id": choice.schedule_id,
        "events": [
            {
                name: getattr(event, name)
                for name in ("kind", "name", "target", "route", "outcome", "schedule_id", "binding", "rebound")
            }
            for event in run.events
        ],
    }
    data.product_route = choice.implementation


@preparation
def pack(data, device, left, *, ordered=False):
    """Record packing separately from the timed operation."""
    mode = data.sparsity
    device.sync()
    start = perf_counter_ns()
    dtype = packed_type(left)
    if mode.startswith("bsr"):
        a = bsr(device, left, int(mode[3:]), dtype)
    elif mode == "coo" and ordered:
        a = coo(device, left, dtype, ordered=True)
    else:
        a = {"csr": csr, "ell": ell, "coo": coo}[mode](device, left, dtype)
    device.sync()
    data.pack_ns = perf_counter_ns() - start
    if a.values.dtype != dtype:
        raise ValueError("Packed values changed precision")
    descriptor = krn.structure(a)
    layout = descriptor.layout.lower().removeprefix("ordered")
    if layout == "bsr":
        layout += str(dict(descriptor.parameters)["block"])
    if layout != mode:
        raise ValueError(f"Expected {mode}, packed {layout}")
    data.storage_bytes = descriptor.nbytes
    data.metadata_bytes = sum(buf.nbytes for buf in descriptor.buffers if buf.name != "values")
    return a
