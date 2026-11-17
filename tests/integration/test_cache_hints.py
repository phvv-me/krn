"""Cache hints on the Metal and host devices: a hint never changes the value. Both printers lower `cache.ldca` and
`cache.stwb` as plain accesses and print nothing for the two prefetches, which are hints, and refuse the other eight
hints by name; those refusals are the tested behaviour. Every kernel guards its element loop by the output's length."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import cache


@kernel
def ldca(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = cache.ldca(x[i])


@kernel
def stwb(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        cache.stwb(out[i], x[i])


@kernel
def ldg(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = cache.ldg(x[i])


@kernel
def ldcg(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = cache.ldcg(x[i])


@kernel
def ldcs(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = cache.ldcs(x[i])


@kernel
def ldlu(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = cache.ldlu(x[i])


@kernel
def ldcv(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = cache.ldcv(x[i])


@kernel
def stcg(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        cache.stcg(out[i], x[i])


@kernel
def stcs(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        cache.stcs(out[i], x[i])


@kernel
def stwt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        cache.stwt(out[i], x[i])


APPLE_REFUSES = (
    ("cache.ldg", ldg),
    ("cache.ldcg", ldcg),
    ("cache.ldcs", ldcs),
    ("cache.ldlu", ldlu),
    ("cache.ldcv", ldcv),
    ("cache.stcg", stcg),
    ("cache.stcs", stcs),
    ("cache.stwt", stwt),
)


@kernel
def prefetch_l1(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        cache.prefetch_l1(x[i])
        out[i] = x[i]


@kernel
def prefetch_l2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        cache.prefetch_l2(x[i])
        out[i] = x[i]


def test_metal_and_host_cache_hints_copy_values_prefetch_is_a_no_op_and_the_rest_are_refused() -> None:
    x = np.arange(8, dtype=np.float32) * 1.5
    for device in krn.devices():
        if device.target.vendor not in ("apple", "cpu"):
            continue
        for kernel_fn in (ldca, stwb, prefetch_l1, prefetch_l2):
            out = np.zeros(8, np.float32)
            kernel_fn[device](x, out, launch=Items(8))
            np.testing.assert_array_equal(out, x, err_msg=f"cache hint on {device.target.arch}")
        for name, kernel_fn in APPLE_REFUSES:
            out = np.zeros(8, np.float32)
            with pytest.raises(TargetError, match=name.removeprefix("cache.")):
                kernel_fn[device](x, out, launch=Items(8))
