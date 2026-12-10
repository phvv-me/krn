import numpy as np
import pytest

import krn
from krn.errors import TargetError


@pytest.mark.hardware
@pytest.mark.parametrize(
    ("queries", "keys"),
    [
        (1, 1),
        (1, 10),
        (1, 100),
        (1, 1024),
        (10, 10),
        (100, 100),
        (128, 128),
    ],
)
def test_neural_engine_scores_and_metal_value_product(queries: int, keys: int) -> None:
    from krn.lang.apple import npu

    device = next((d for d in krn.devices() if d.target.arch == "apple_m4"), None)
    if device is None or npu.unavailable():
        pytest.skip("requires an M4 GPU and Neural Engine")
    pytest.importorskip("mlx.core")
    from ..bench.flash_attention.common import reference
    from ..bench.flash_attention.neural_engine import prepare

    rng = np.random.default_rng(20261202)
    host = [rng.uniform(-1, 1, (n, 1, 2, 64)).astype(np.float16) for n in (queries, keys, keys)]
    inputs = [krn.tensor(np.ascontiguousarray(x.transpose(1, 2, 0, 3)), device=device) for x in host]
    run = prepare(*inputs, npu_rows=None)
    for _ in range(2):
        result = np.asarray(run()).transpose(2, 0, 1, 3)
        assert result.dtype == np.float16
        np.testing.assert_allclose(result.astype(np.float64), reference(*host), rtol=0.001, atol=0.00002)


@pytest.mark.hardware
def test_neural_engine_keeps_batches_and_heads_independent() -> None:
    from krn.lang.apple import npu

    device = next((d for d in krn.devices() if d.target.arch == "apple_m4"), None)
    if device is None or npu.unavailable():
        pytest.skip("requires an M4 GPU and Neural Engine")
    pytest.importorskip("mlx.core")
    from ..bench.flash_attention.common import reference
    from ..bench.flash_attention.neural_engine import prepare

    rng = np.random.default_rng(113)
    host = [rng.integers(-2, 3, shape).astype(np.float16) for shape in ((3, 2, 3, 64), (37, 2, 3, 64), (37, 2, 3, 32))]
    host[0][:, 0, 0] = 0
    host[0][:, 1, 2] = 64
    host[1][:, 1, 2] = 64
    host[1][0, 1, 2, 0] += 1
    inputs = [krn.tensor(np.ascontiguousarray(x.transpose(1, 2, 0, 3)), device=device) for x in host]
    result = np.asarray(prepare(*inputs, npu_rows=None)()).transpose(2, 0, 1, 3)
    np.testing.assert_allclose(result.astype(np.float64), reference(*host), rtol=0.001, atol=0.00002)


@pytest.mark.hardware
@pytest.mark.parametrize(("queries", "keys", "npu_rows"), [(65, 37, 17), (1, 129, 31)])
def test_split_attention_on_both_engines(queries: int, keys: int, npu_rows: int) -> None:
    from krn.lang.apple import npu

    device = next((d for d in krn.devices() if d.target.arch == "apple_m4"), None)
    if device is None or npu.unavailable():
        pytest.skip("requires an M4 GPU and Neural Engine")
    pytest.importorskip("mlx.core")
    from krn.lib.candidates import Declined

    from ..bench.flash_attention.common import reference
    from ..bench.flash_attention.neural_engine import prepare

    rng = np.random.default_rng(113)
    host = [rng.uniform(-1, 1, (n, 2, 3, 64)).astype(np.float16) for n in (queries, keys, keys)]
    inputs = [krn.tensor(np.ascontiguousarray(x.transpose(1, 2, 0, 3)), device=device) for x in host]
    with pytest.raises(Declined, match="each engine"):
        prepare(*inputs, npu_rows=keys if queries == 1 else queries)
    run = prepare(*inputs, npu_rows=npu_rows)
    for peak in (0, keys - 1):
        host[1][peak] = 8 * host[0][0]
        np.copyto(np.asarray(inputs[1]), host[1].transpose(1, 2, 0, 3))
        result = np.asarray(run()).transpose(2, 0, 1, 3)
        np.testing.assert_allclose(result.astype(np.float64), reference(*host), rtol=0.001, atol=0.00002)


@pytest.mark.hardware
def test_neural_engine_binds_named_ports() -> None:
    from krn.lang.apple import npu

    device = next((d for d in krn.devices() if d.target.arch == "apple_m4"), None)
    if device is None or npu.unavailable():
        pytest.skip("requires the M4 Neural Engine")
    shape = (1, 128, 64)
    spec = "tensor<fp16, [1, 128, 64]>"
    header, _, _ = npu.matmul_mil(32, 32, 32).partition("    func")
    mil = (
        f"{header}    func main<ios18>({spec} q, {spec} k) {{\n"
        f'        {spec} z = sub(x=q, y=k)[name=string("z")];\n'
        f'        {spec} a = add(x=q, y=k)[name=string("a")];\n'
        "    } -> (z, a);\n}\n"
    )
    p = npu.program(("named-attention-ports", mil), mil)
    q, k = (krn.tensor(np.full(shape, n, np.float16), device=device) for n in (7, 3))
    z, a = (krn.empty(shape, dtype=krn.T.f16, device=device) for _ in range(2))
    device.sync()
    readonly = npu.surface_of(device._import_dlpack(q, krn.T.f16))
    inputs, outputs = p.bind({"q": readonly, "k": npu.surface_of(k)}, {"z": npu.surface_of(z), "a": npu.surface_of(a)})
    p.evaluate(inputs, outputs)
    np.testing.assert_array_equal(z.numpy(), 4)
    np.testing.assert_array_equal(a.numpy(), 10)
    protected = krn.zeros(shape, dtype=krn.T.f16, device=device)
    destination = npu.surface_of(device._import_dlpack(protected, krn.T.f16))
    with pytest.raises(TargetError, match="does not permit writes"):
        p.evaluate(inputs, (outputs[0], destination))
    np.testing.assert_array_equal(protected.numpy(), 0)
