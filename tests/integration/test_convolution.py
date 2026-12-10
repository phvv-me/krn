import itertools

import ml_dtypes
import numpy as np
import pytest

import krn
from krn.errors import PlacementError
from krn.lib.candidates import Declined
from krn.lib.convolution import Conv
from krn.lib.convolution.call import Call, convolved

CASES = {
    "1-D": ((2, 4, 19), (6, 4, 3), Conv()),
    "1-D dilated and padded": ((2, 4, 19), (6, 4, 3), Conv(padding=2, dilation=2)),
    "1-D strided": ((2, 4, 19), (6, 4, 3), Conv(stride=2, padding=1)),
    "2-D": ((2, 3, 9, 11), (5, 3, 3, 2), Conv()),
    "2-D padded and dilated": ((2, 3, 9, 11), (5, 3, 3, 2), Conv(padding=(1, 2), dilation=(2, 1))),
    "2-D strided": ((2, 3, 9, 11), (5, 3, 3, 2), Conv(stride=(2, 3), padding=1)),
    "2-D grouped": ((2, 4, 9, 11), (6, 2, 3, 3), Conv(groups=2, padding=1)),
    "2-D depthwise": ((2, 4, 9, 11), (4, 1, 3, 3), Conv(groups=4, padding=1)),
    "2-D pointwise": ((2, 4, 9, 11), (6, 4, 1, 1), Conv()),
    "3-D": ((1, 3, 5, 6, 7), (4, 3, 2, 3, 2), Conv(padding=(0, 1, 0))),
    "3-D strided and grouped": (
        (2, 4, 6, 7, 8),
        (6, 2, 2, 3, 2),
        Conv(stride=(2, 1, 3), padding=(1, 0, 2), dilation=(1, 2, 1), groups=2),
    ),
    "3-D padded empty windows": ((1, 2, 2, 3, 4), (3, 2, 2, 2, 2), Conv(padding=(4, 5, 0))),
    "3-D transposed and strided": (
        (1, 4, 4, 3, 5),
        (4, 3, 2, 3, 2),
        Conv(
            stride=(3, 1, 2), dilation=(1, 2, 1), padding=(1, 2, 0), output_padding=(2, 0, 1), groups=2, transposed=True
        ),
    ),
    "1-D transposed": ((2, 4, 9), (4, 3, 3), Conv(transposed=True)),
    "2-D transposed": ((2, 4, 6, 7), (4, 3, 3, 2), Conv(transposed=True, padding=1)),
    "2-D transposed and strided": (
        (2, 4, 6, 7),
        (4, 3, 3, 3),
        Conv(transposed=True, stride=2, padding=1, output_padding=1),
    ),
    "2-D transposed and grouped": ((2, 4, 6, 7), (4, 3, 3, 3), Conv(transposed=True, groups=2, dilation=2)),
    "3-D transposed": ((1, 4, 4, 5, 3), (4, 2, 2, 3, 2), Conv(transposed=True)),
}


def _per_axis(value: int | tuple[int, ...], rank: int) -> tuple[int, ...]:
    return (value,) * rank if isinstance(value, int) else value


def _direct(x: np.ndarray, w: np.ndarray, conv: Conv) -> np.ndarray:
    """The convolution by its definition, in float64: each tap of each filter added where it lands."""
    rank, groups = x.ndim - 2, conv.groups
    stride, padding, dilation, extra = (
        _per_axis(value, rank) for value in (conv.stride, conv.padding, conv.dilation, conv.output_padding)
    )
    taps, inner = w.shape[2:], x.shape[1] // groups
    window = list(zip(x.shape[2:], taps, stride, padding, dilation, extra, strict=True))
    if conv.transposed:
        outer = w.shape[1]
        sizes = [(i - 1) * s - 2 * p + d * (k - 1) + e + 1 for i, k, s, p, d, e in window]
        padded = np.zeros((x.shape[0], outer * groups, *(n + 2 * p for n, p in zip(sizes, padding, strict=True))))
        for group, tap in itertools.product(range(groups), itertools.product(*map(range, taps))):
            part = x[:, group * inner : (group + 1) * inner].astype(np.float64)
            weights = w[(slice(group * inner, (group + 1) * inner), slice(None), *tap)].astype(np.float64)
            landed = np.einsum("nc...,cf->nf...", part, weights)
            where = tuple(
                slice(k * d, k * d + (i - 1) * s + 1, s)
                for k, d, s, i in zip(tap, dilation, stride, x.shape[2:], strict=True)
            )
            padded[(slice(None), slice(group * outer, (group + 1) * outer), *where)] += landed
        return padded[(..., *(slice(p, p + n) for p, n in zip(padding, sizes, strict=True)))]
    outer = w.shape[0] // groups
    sizes = [(i + 2 * p - d * (k - 1) - 1) // s + 1 for i, k, s, p, d, _ in window]
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), *((p, p) for p in padding)))
    out = np.zeros((x.shape[0], w.shape[0], *sizes))
    for group, tap in itertools.product(range(groups), itertools.product(*map(range, taps))):
        where = tuple(
            slice(k * d, k * d + (n - 1) * s + 1, s) for k, d, s, n in zip(tap, dilation, stride, sizes, strict=True)
        )
        part = padded[(slice(None), slice(group * inner, (group + 1) * inner), *where)]
        weights = w[(slice(group * outer, (group + 1) * outer), slice(None), *tap)].astype(np.float64)
        out[:, group * outer : (group + 1) * outer] += np.einsum("nc...,fc->nf...", part, weights)
    return out


@pytest.mark.hardware
def test_portable_depthwise_convolution_beyond_the_cuda_z_limit() -> None:
    host = ((np.arange(65537) % 251) - 125).astype(np.float32).reshape(-1, 1, 1)
    weights = np.array([[[1, 2, 3]]], np.float32)
    for device in krn.devices():
        x, w = (krn.tensor(v, device=device) for v in (host, weights))
        out = krn.empty(host.shape, dtype=krn.T.f32, device=device)
        Call(conv=Conv(padding=1), x=x, w=w).own(out)
        np.testing.assert_array_equal(out.numpy(), 2 * host)


@pytest.mark.hardware
def test_a_convolution_matches_its_definition_on_every_device() -> None:
    rng = np.random.default_rng(20261129)
    for device in krn.devices():
        for name, (shape, kernel, conv) in CASES.items():
            x, w = rng.uniform(-1, 1, shape).astype(np.float32), rng.uniform(-1, 1, kernel).astype(np.float32)
            got = conv(krn.tensor(x, device=device), krn.tensor(w, device=device)).numpy()
            np.testing.assert_allclose(got, _direct(x, w, conv), atol=2e-5, err_msg=f"{name} on {device}")


@pytest.mark.hardware
@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
def test_every_convolution_body_that_takes_a_call_matches_its_definition(dtype) -> None:
    rng = np.random.default_rng(20261206)
    tolerance = max(float(ml_dtypes.finfo(dtype).eps), 2e-5)
    for device in krn.devices():
        bodies = [body for condition, body in convolved.nodes if condition.matches(device.target)]
        for name, (shape, kernel, conv) in CASES.items():
            x, w = rng.uniform(-1, 1, shape).astype(dtype), rng.uniform(-1, 1, kernel).astype(dtype)
            expected = _direct(x, w, conv)
            call = Call(conv=conv, x=krn.tensor(x, device=device), w=krn.tensor(w, device=device))
            for body in (*bodies, convolved.portable):
                out = krn.empty(expected.shape, dtype=call.x.dtype, device=device)
                try:
                    body(call.x, call.w, out, call)
                except Declined:
                    continue
                label = f"{name} on {device.target.arch} by {convolved.labels.get(body, convolved.own)}"
                got = out.numpy().astype(np.float64)
                np.testing.assert_allclose(got, expected, rtol=tolerance, atol=tolerance, err_msg=label)


@pytest.mark.hardware
def test_long_transposed_volume_reductions_preserve_cancellation_and_groups() -> None:
    from krn.lang.apple import mpsgraph

    device = next((d for d in krn.devices() if d.target.vendor == "apple"), None)
    if device is None:
        pytest.skip("requires MPSGraph on an Apple GPU")
    # Only image 40 and filter 5 of the failing batch contribute. Each PCG64 word supplies two FP32 draws.
    rng = np.random.PCG64(20261111)
    draws = np.random.Generator(rng)
    image_words = 32 * 16 * 32 * 64 // 2
    rng.advance(40 * image_words)
    image = (draws.random((32, 16, 32, 64), dtype=np.float32) * 2 - 1)[:, 3:6, 14:19, 1:8].astype(np.float16)
    rng.advance(59 * image_words)
    filters = (draws.random((32, 16, 3, 5, 7), dtype=np.float32) * 2 - 1)[:, 5:6].astype(np.float16)
    for groups in (1, 2):
        x, w = image, filters
        if groups == 2:
            x = np.concatenate([image, image[:1] * 0, -image, image[:1]], axis=0)
            w = np.concatenate([filters, filters[:1], filters, filters[:1]], axis=0)
        conv = Conv(transposed=True, groups=groups)
        inputs, weights = (krn.tensor(a, device=device) for a in (x[None], w))
        call = Call(conv=conv, x=inputs, w=weights)
        out = krn.empty(call.problem.out, dtype=inputs.dtype, device=device)
        mpsgraph.convolve(inputs, weights, out, call.problem, device.launch_stream())
        np.testing.assert_allclose(out.numpy(), _direct(x[None], w, conv), rtol=0.001, atol=0.0001)


@pytest.mark.hardware
@pytest.mark.parametrize(
    ("x_shape", "w_shape", "conv", "shape"),
    [
        ((0, 2, 5), (3, 2, 2), Conv(), (0, 3, 4)),
        ((1, 2, 1, 5), (3, 2, 2, 2), Conv(), (1, 3, 0, 4)),
        ((1, 2, 0, 5), (3, 2, 1, 2), Conv(padding=1), (1, 3, 2, 6)),
        ((1, 2, 0), (2, 3, 3), Conv(transposed=True), (1, 3, 2)),
    ],
)
def test_empty_convolution_preserves_the_shape_and_zero_contribution(
    x_shape: tuple[int, ...], w_shape: tuple[int, ...], conv: Conv, shape: tuple[int, ...]
) -> None:
    for device in krn.devices():
        x, w = (krn.tensor(np.ones(s, dtype=np.float16), device=device) for s in (x_shape, w_shape))
        result = conv(x, w)
        assert result.device is device and result.numpy().dtype == np.float16
        np.testing.assert_array_equal(result.numpy(), np.zeros(shape, np.float16))


@pytest.mark.hardware
def test_empty_convolution_checks_operand_devices() -> None:
    for source, other in itertools.permutations(krn.devices(), 2):
        x = krn.empty((0, 2, 3), dtype=krn.T.f16, device=source)
        w = krn.empty((4, 2, 1), dtype=krn.T.f16, device=other)
        with pytest.raises(PlacementError, match="cannot infer the device"):
            Conv()(x, w)


@pytest.mark.hardware
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("pointwise", [False, True])
def test_convolution_reads_permuted_inputs_and_filters(transposed: bool, pointwise: bool) -> None:
    rng = np.random.default_rng(91)
    x = rng.normal(size=(2, 4, 5, 7)).astype(np.float32)
    axes = (1, 1) if pointwise else (2, 3)
    w = rng.normal(size=(4, 3, *axes) if transposed else (6, 2, *axes)).astype(np.float32)
    conv = Conv(groups=2, transposed=transposed)
    expected = _direct(x.swapaxes(2, 3), w.swapaxes(2, 3), conv)
    for device in krn.devices():
        a, b = (krn.tensor(v, device=device).transpose(0, 1, 3, 2) for v in (x, w))
        np.testing.assert_allclose(conv(a, b).numpy(), expected, atol=2e-5, err_msg=device.target.arch)


@pytest.mark.hardware
def test_invalid_convolution_operands_are_rejected_before_dispatch() -> None:
    for device in krn.devices():
        x = krn.tensor(np.ones((1, 4, 5), np.float32), device=device)
        w = krn.tensor(np.ones((4, 4, 3), np.float32), device=device)
        half = krn.tensor(np.ones(w.shape, np.float16), device=device)
        with pytest.raises(TypeError, match="matching input and filter dtypes"):
            Conv()(x, half)
        with pytest.raises(ValueError, match="matching spatial axes"):
            Conv()(x, w.reshape(4, 4, 1, 3))
        for conv, reason in (
            (Conv(groups=0), "channels"),
            (Conv(groups=2), "channels"),
            (Conv(stride=0), "positive strides"),
            (Conv(dilation=0), "dilations"),
            (Conv(padding=-1), "nonnegative padding"),
            (Conv(stride=(1, 1)), "spatial values"),
            (Conv(transposed=True, stride=2, output_padding=2), "output padding"),
        ):
            with pytest.raises(ValueError, match=reason):
                conv(x, w)
