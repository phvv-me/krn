from dataclasses import replace
from functools import partial

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, Vector, items, kernel, lib
from tests.bench.common.py.block_operands import measure, place_inputs
from tests.bench.common.py.block_products import product_plan
from tests.bench.L1_matmul.common import matrix_shapes

TRIANGLES = {"upper": 1, "lower": -1}


@kernel
def keep(out: Matrix[T.f32], side: T.i64) -> None:
    for r, c in items(out):
        if (c - r) * side < 0:
            out[r, c] = 0.0


@kernel
def rows_scaled[E: T.fp](a: Vector[E], b: Matrix[E], out: Matrix[T.f32]) -> None:
    for r, c in items(out):
        out[r, c] = a[r].to(T.f32) * b[r, c].to(T.f32)


@kernel
def scaled[E: T.fp](a: Matrix[E], out: Matrix[T.f32], scale: T.f32) -> None:
    for r, c in items(a):
        out[r, c] = a[r, c].to(T.f32) * scale


def triangle(plan, side):
    out = plan()
    keep(out, side)
    return out


def batch(plans):
    for plan in plans:
        plan()


def plan_for(a, b, device):
    left, right = (krn.tensor(x, device=device) for x in (a, b))
    out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
    return lib.plan_matmul(left, right, out=out)


@setup
def check(data, bench, device):
    a, *rest = data.inputs
    if not rest or data.params.get("diagonal"):
        held, unpack = place_inputs(data, device)
        out = krn.empty(held[-1].shape, dtype=T.f32, device=device)
        if rest:
            measure(bench, unpack, rows_scaled, *held, out)
        else:
            measure(bench, unpack, scaled, held[0], out, data.params["scalar"])
        data.check(out.numpy())
        return
    (b,) = rest
    if b.ndim == 3:
        if not data.encoded:
            left, right = (krn.tensor(x, device=device) for x in (a, b))
            out = krn.empty((*a.shape[:-1], b.shape[-1]), dtype=T.f32, device=device)
            data.check(bench(lib.matmul)(left, right, out=out).numpy())
            return
        plans, unpack, moved = [], [], 0
        for encoded in data.encoded:
            decode, plan, bytes_moved = product_plan(encoded, a.shape[1:], b.shape[1:], device)
            unpack.extend(decode)
            plans.append(plan)
            moved += bytes_moved
        data.work = replace(data.work, bytes=moved)
        measure(bench, unpack, batch, plans)
        data.check(np.stack([plan.out.numpy() for plan in plans]))
        return
    left_shape, right_shape, out_shape = matrix_shapes(a.shape, b.shape)
    if data.encoded:
        unpack, plan, moved = product_plan(
            data.encoded, left_shape, right_shape, device, symmetric=data.params.get("symmetric", False)
        )
        data.work = replace(data.work, bytes=moved)
    else:
        unpack, plan = (), plan_for(a.reshape(left_shape), b.reshape(right_shape), device)
    side = TRIANGLES.get(data.params.get("triangle", ""))
    run = partial(triangle, plan, side) if side else plan
    result = measure(bench, unpack, run)
    data.check(result.numpy().reshape(out_shape))
