import numpy as np
import pytest

import krn

torch = pytest.importorskip("torch")

from krn import Vector, items, kernel  # noqa: E402 - follows the named skip above
from krn import types as T  # noqa: E402

LENGTH = 65536
SHIFTS = (0, 1, 3, 0, 3, 3, 0)


@kernel
def copy_into(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i]


@pytest.mark.hardware
def test_card_memory_at_an_address_off_16_bytes_launches_in_turn_with_memory_on_it() -> None:
    """A kernel's vector accesses count on a tensor pointer on 16 bytes: a launch passes one and the rest in the
    offset, whether it is encoded anew, taken from an earlier tensor of the same view or prepared."""
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA device here")
    device = next(d for d in krn.devices() if d.target.vendor == "nv")
    host = np.random.default_rng(0).uniform(-2, 2, 2 * LENGTH + 8).astype(np.float32)
    for dtype, held, tolerance in ((torch.float32, T.f32, 1e-5), (torch.float16, T.f16, 2e-3)):
        whole = torch.from_numpy(host).to("cuda").to(dtype)
        for shift in SHIFTS:
            view = whole[shift : shift + 2 * LENGTH].reshape(2, LENGTH)
            got = krn.la.normalize(krn.asarray(view, dtype=held, device=device), 1, scale=krn.la.norm).numpy()
            x = view.float().cpu().numpy().astype(np.float64)
            want = x / np.sqrt((x * x).sum(axis=1, keepdims=True))
            np.testing.assert_allclose(got, want, atol=tolerance, err_msg=f"{held.__name__} at {view.data_ptr() % 16}")
    out = krn.empty(LENGTH, dtype=T.f32, device=device)
    whole = torch.from_numpy(host).to("cuda")
    for shift in SHIFTS:
        with device:
            copy_into(krn.asarray(whole[shift : shift + LENGTH], dtype=T.f32, device=device), out)
        np.testing.assert_array_equal(out.numpy(), host[shift : shift + LENGTH], err_msg=f"a copy at shift {shift}")
