from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter_ns

from kbench.marker import preparation

import krn
from krn.la import N2M4, NM, Symmetric
from krn.la.sparse import bsr, coo, csr, ell
from krn.lang.nv import sparse_unit_refusal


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
def stored(structure, device, left, dtype):
    """The operand in the storage of its structure. The entries of a 2:4 matrix that no sparse tensor core of the
    device multiplies are stored by rows."""
    if structure == "symmetric":
        return Symmetric.from_dense(krn.tensor(left, device=device))
    if structure == "nm" and dtype in (krn.T.f16, krn.T.bf16) and sparse_unit_refusal(device.target) is None:
        return NM.from_dense(krn.tensor(left, device=device), N2M4)
    if structure.startswith("bsr"):
        return bsr(device, left, int(structure[3:]), dtype)
    return {"csr": csr, "ell": ell, "coo": coo, "nm": csr}[structure](device, left, dtype)


@preparation
def pack(data, device, left):
    """Record packing separately from the timed operation."""
    device.sync()
    start = perf_counter_ns()
    dtype = packed_type(left)
    a = stored(data.structure, device, left, dtype)
    device.sync()
    data.pack_ns = perf_counter_ns() - start
    if a.values.dtype != dtype:
        raise ValueError("Packed values changed precision")
    descriptor = krn.structure(a)
    layout = descriptor.layout.lower().removeprefix("ordered")
    if layout == "bsr":
        layout += str(dict(descriptor.parameters)["block"])
    if layout != data.structure and (data.structure, layout) != ("nm", "csr"):
        raise ValueError(f"Expected {data.structure}, packed {layout}")
    data.product_route = layout
    data.storage_bytes = descriptor.nbytes
    data.metadata_bytes = sum(buf.nbytes for buf in descriptor.buffers if buf.name != "values")
    return a
