"""Check results after packed operands change, which the device guards recheck."""

import numpy as np
import pytest

import krn
from krn.la.sparse import coo, csr
from krn.ops.tensor_copy import copy_into

from .test_attn import reference
from .test_structured_product import advance_last_key

pytestmark = pytest.mark.hardware


def test_attention_guard(device):
    rng = np.random.default_rng(751)
    arrays = [rng.uniform(-1, 1, (1, 2, n, 100)).astype(np.float32) for n in (16, 320, 320)]
    inputs = [krn.tensor(a, device=device) for a in arrays]
    support = np.zeros((16, 320), np.float32)
    support[:, :256] = 1
    mask = csr(device, support)

    def call():
        return krn.nn.attn(*inputs, mask=mask)

    for _ in range(4):
        call()
    for change in ("none", "zero", "shift", "none"):
        support[0, 0] = 0 if change == "zero" else 1
        support[0, 255:257] = (0, 1) if change == "shift" else (1, 0)
        keys = np.tile(np.arange(256, dtype=np.uint32), (16, 1))
        keys[0, -1] += int(change == "shift")
        copy_into(krn.tensor(keys.ravel(), device=device), mask.indices)
        values = np.take_along_axis(support, keys, axis=1)
        copy_into(krn.tensor(values.ravel(), device=device), mask.values)
        np.testing.assert_allclose(call().numpy(), reference(*arrays, keep=support != 0), rtol=1e-4, atol=1e-5)


def test_ragged_coo_rechecks_row_boundaries(device):
    """Move entries between rows without changing storage or the packed hints."""
    rng = np.random.default_rng(176)
    arrays = [rng.uniform(-1, 1, (1, 1, n, 100)).astype(np.float32) for n in (16, 448, 448)]
    inputs = [krn.tensor(x, device=device) for x in arrays]
    lengths = [128] * 8 + [384] * 8
    moved = [0, 1, 127, 128] * 2 + [448] * 8
    mask = coo(device, np.arange(448) < np.array(lengths)[:, None], ordered=True)
    for sizes in (lengths, moved, lengths):
        support = np.arange(448) < np.array(sizes)[:, None]
        rows, cols = np.nonzero(support)
        for data, target in ((rows, mask.row_indices), (cols, mask.column_indices)):
            copy_into(krn.tensor(data.astype(np.uint32), device=device), target)
        for _ in range(2):
            result = krn.nn.attn(*inputs, mask=mask)
            np.testing.assert_allclose(result.numpy(), reference(*arrays, keep=support), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("width", [16, 48])
def test_syrk_guard(device, width):
    if device.target.arch not in ("sm_86", "sm_110a", "sm_120a", "apple_m4"):
        pytest.skip("requires guarded register tiles")
    left = np.zeros((512, 128), np.float32)
    left[:, :width] = np.random.default_rng(755).choice([-1, 1], size=(512, width))
    rows = csr(device, left, krn.T.f16)
    for changed in (False, True):
        if changed:
            advance_last_key(rows.indices)
            left[-1, width - 1 : width + 1] = (0, left[-1, width - 1])
        actual = krn.la.syrk(rows)
        np.testing.assert_array_equal(actual.numpy(), left.astype(np.float64) @ left.T)


@pytest.mark.parametrize("runs", [3, 8, 32])
def test_gram_cross_slot_matches(device, runs):
    """Two tiles can share intervals at different offsets in their packed inputs."""
    if device.target.arch not in ("apple_m4", "sm_86", "sm_89", "sm_110a", "sm_120a"):
        pytest.skip("requires staged register tiles")
    if (device.target.arch == "apple_m4" and runs > 4) or (device.target.arch == "sm_110a" and runs > 16):
        pytest.skip("panel exceeds the device staging limit")
    width = 16 * runs
    left = np.zeros((512, width + 16), np.float32)
    left[:16, :width] = 1
    left[16:, 16:] = 2
    rows = csr(device, left)
    actual = krn.la.syrk(rows)
    np.testing.assert_array_equal(actual.numpy(), left.astype(np.float64) @ left.T)
