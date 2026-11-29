"""A same-size 3 by 3 convolution with `x[...].pad[1, 1](0.0).conv[3, 3](w)`: a weighted sum over every window

`conv` takes the valid windows of its block and sums each one against the weights, so a same-size result pads the
block first. The image is one block here, because a pad frames each block on its own: a block seam in a multi-block
launch would see zeros where the neighbor's pixels belong, and the halo for that case is a later feature. Without the
pad the valid result is 6 by 6, and storing it into the 8 by 8 output is refused at capture with its shape. The device
is checked against a float64 NumPy correlation of the zero-padded image, with nine products per output.

Milestone: 4
Topics: block templates, convolution, zero padding, valid windows
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import logging

import numpy as np

import krn
from krn import Blocks, Const, Matrix, kernel, struct
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError

log = logging.getLogger("510_tiles_convolve_with_pad_and_conv")


@struct
class Image:
    rows: Const[int] = 8
    cols: Const[int] = 256


@kernel
def conv_same(t: Image, x: Matrix[T.f32], w: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[0 : t.rows, 0 : t.cols] = x[0 : t.rows, 0 : t.cols].pad[1, 1](0.0).conv[3, 3](w[0:3, 0:3])


@kernel
def conv_valid(x: Matrix[T.f32], w: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[0:8, 0:8] = x[0:8, 0:8].conv[3, 3](w[0:3, 0:3])


def correlate_same(image: np.ndarray, w: np.ndarray) -> np.ndarray:
    """out[i, j] = sum over a, b of the zero-padded image at (i + a, j + b) times w[a, b], in float64."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(image.astype(np.float64), 1), (3, 3))
    return np.einsum("ijab,ab->ij", windows, w.astype(np.float64))


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    small = np.arange(16, dtype=np.float32).reshape(4, 4)
    w_small = np.array([[0, 1, 0], [0, 0, 0], [0, 0, -1]], np.float32)  # out[0, 0] is -x[1, 1] = -5 by hand
    y = np.zeros((4, 4), np.float32)
    conv_same[device](Image(rows=4, cols=4), small, w_small, y, launch=Blocks(1))
    np.testing.assert_allclose(y, correlate_same(small, w_small), rtol=0, atol=1e-6)
    log.info("%s 4x4 image, same-size correlation: %s", level, y.tolist())

    rng = np.random.default_rng(0)  # seed 0 for the image and the weights
    image = rng.standard_normal((8, 256)).astype(np.float32)
    weights = rng.standard_normal((3, 3)).astype(np.float32)
    y = np.zeros((8, 256), np.float32)
    conv_same[device](Image(), image, weights, y, launch=Blocks(1))
    tolerance = 9 * np.finfo(np.float32).eps * np.abs(image).max() * np.abs(weights).max()  # 9 products per output
    error = np.abs(y - correlate_same(image, weights)).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s 8x256 image, 3x3 weights: max abs error %.3g <= %.3g", level, error, tolerance)

    try:
        capture(conv_valid, target=device.target)
    except CaptureError as refusal:
        assert "cannot store f32 tile (6, 6) into f32 slice (8, 8)" in str(refusal), str(refusal)
        log.info("%s valid convolution refused before launch: cannot store f32 tile (6, 6) into (8, 8)", level)
    else:
        raise AssertionError("expected CaptureError: the valid 6 by 6 result does not fit an 8 by 8 output")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
