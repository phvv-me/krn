"""GELU with a bias in the tile style: a slice read is a load, a slice write a store

There is no `load`, `store`, mask or pointer. `x[rows, cols]` reads a tile, methods on tiles are elementwise and chain
as they do in PyTorch, and `y[rows, cols] = tile` writes it. `block.tile(rows, cols)` names the tile a block owns, a
`@struct` of `Const` fields is the configuration in the brackets (`gelu_bias[Tiling()](x, bias, y)`), and the launch
geometry follows from the output and the tile. The compiler owns staging, and the lanes beyond the edge of the tensor
are invalid: they read as nothing, take part in nothing and are not stored, so there is no remainder code. The 100 by
300 input is ragged for a 32 by 256 tile, so the edge blocks are partial.

Milestone: 1
Topics: tiles, tile methods, configuration, invalid lanes
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import Const, block, kernel, struct
from krn import types as T

SIGMOID_SCALE = 1.702  # gelu(x) is close to x * sigmoid(1.702 x)

log = logging.getLogger("110_language_write_gelu_with_a_bias_in_tile_style")


@struct
class Tiling:
    rows: Const[int] = 32
    cols: Const[int] = 256


@kernel
def gelu_bias(t: Tiling, x: T.mf16, bias: T.vf16, y: T.mf16) -> None:
    """y = gelu(x + bias) with the sigmoid approximation x * sigmoid(1.702 x), computed in float32."""
    rows, cols = block.tile(t.rows, t.cols)
    v = x[rows, cols].to(T.f32).add(bias[cols].to(T.f32))  # the 1-D bias tile broadcasts along rows
    y[rows, cols] = v.div(v.mul(-SIGMOID_SCALE).exp().add(1.0))


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    x_host = rng.standard_normal((100, 300)).astype(np.float16)
    bias_host = rng.standard_normal(300).astype(np.float16)
    x, bias, y = (
        krn.tensor(x_host, device=device),
        krn.tensor(bias_host, device=device),
        krn.empty((100, 300), dtype=T.f16, device=device),
    )
    gelu_bias[Tiling()](x, bias, y)  # the geometry is inferred from y and the tile: 4 x 2 blocks, the edges ragged
    v = x_host.astype(np.float32) + bias_host.astype(np.float32)
    # float16 keeps 10 fraction bits, so a stored value is within 2**-11 relative of the exact one, and rtol is 2**-10.
    # Below 2**-14 float16 is subnormal and its spacing is 2**-24, which the absolute tolerance covers.
    np.testing.assert_allclose(
        y.numpy().astype(np.float32), v / (1 + np.exp(-SIGMOID_SCALE * v)), rtol=2**-10, atol=2**-24
    )
    log.info("%s gelu_bias on %d x %d agrees with numpy", level, *x_host.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
