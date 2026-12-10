import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.compiler.dtypes import F32, sint
from krn.facts.portability import PORTABLE
from krn.facts.targets import Target

NOT_PORTABLE = {"exp", "exp2", "exp10", "log", "log2", "log10", "pow", "rsqrt", "sinpi", "tanpi", "atan", "atan2"}
# each op the flush table names, by the column its kernel writes, on float32 subnormal inputs or results
MEASURED = ("add", "sub", "mul", "div", "fma", "minimum", "maximum", "sqrt", "compare")
# the x, y and z of each row: float32 subnormals, and partners whose results are subnormal
SUBNORMALS = np.array(
    [[3e-40, 1e-39, -2e-40, 5e-39, 2e-40], [2e-40, 0.5, 4.0, -1e-40, 3e-40], [1e-40, -3e-40, 2e-40, 0.0, 0.0]],
    np.float32,
)


def test_add_f32_is_portable_where_subnormals_are_measured_and_not_flushed() -> None:
    assert PORTABLE["add"].covers(F32, Target.of("avx512"))
    assert not PORTABLE["add"].covers(F32, Target.of("apple_m4"))
    assert PORTABLE["add"].covers(F32, Target.of("sm_90a"))
    assert not PORTABLE["add"].covers(F32, Target.of("gfx942"))


def test_each_device_covers_add_f32_as_its_measured_denormal_data_says() -> None:
    for device in krn.devices():
        arch = str(device.target.arch)
        flushes = device.target.denormal_flushes
        assert PORTABLE["add"].covers(F32, device.target) == (flushes is not None and "add" not in flushes), arch


def test_integer_arithmetic_is_portable_on_every_target_and_non_portable_functions_are_absent() -> None:
    assert PORTABLE["integer"].covers(sint(32), Target.of("sm_90a"))
    assert PORTABLE["integer"].covers(sint(32), Target.of("gfx942"))
    assert not PORTABLE.keys() & NOT_PORTABLE


@kernel
def subnormal_ops(x, y, z, out) -> None:
    for i in items(x):
        out[i, 0] = x[i] + y[i]
        out[i, 1] = x[i] - y[i]
        out[i, 2] = x[i] * y[i]
        out[i, 3] = x[i] / y[i]
        out[i, 4] = krn.math.fma(x[i], y[i], z[i])
        out[i, 5] = krn.math.min(x[i], y[i])
        out[i, 6] = krn.math.max(x[i], y[i])
        out[i, 7] = krn.math.sqrt(abs(x[i]))
        out[i, 8] = 1.0 if x[i] > 0.0 else 0.0


def test_each_device_flushes_float32_subnormals_as_its_table_says() -> None:
    """A device keeps or flushes each op's subnormals as its `denormal_flushes` records.

    An unmeasured device fails with what it measured, which is the row to record."""
    x, y, z = SUBNORMALS
    fused = x.astype(np.float64) * y + z
    want = np.stack(
        (x + y, x - y, x * y, x / y, fused, np.minimum(x, y), np.maximum(x, y), np.sqrt(np.abs(x)), x > 0), axis=1
    ).astype(np.float32)
    for device in krn.devices():
        with device:
            out = krn.empty((x.size, len(MEASURED)), dtype=T.f32)
            subnormal_ops(krn.tensor(x), krn.tensor(y), krn.tensor(z), out)
        flushed = {op for k, op in enumerate(MEASURED) if not np.array_equal(out.numpy()[:, k], want[:, k])}
        assert device.target.denormal_flushes is not None, f"{device.target.arch} is unmeasured; it flushes {flushed}"
        assert flushed == set(MEASURED) & set(device.target.denormal_flushes), (device.target.arch, sorted(flushed))
