"""Special function folder E2 in Helion: gammaln as torch.lgamma (libdevice's lgammaf) below 12 and Stirling's series
(Abramowitz and Stegun 6.1.41 through x^-5, next term below 2e-11 at 12) from 12 on, where lgammaf is up to 1.4
float32 spacings off (2.1e-5 near 50 on the RTX 3090, past the folder's atol). The series keeps (x - 1/2) ln x - x to
one rounding: the product's error comes back exactly from Dekker's product with Veltkamp's split, and the
difference's from Fast2Sum, both exact since FMA contraction is off. In 1024-element tiles over the flat input, the
1-D elementwise form of upstream examples/add.py (revision v1.6.0); the ragged last tile is masked by the compiler."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


def _split(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Veltkamp's split of float32 values into a high half of 12 bits and the exact rest."""
    c = a * 4097.0
    high = c - (c - a)
    return high, a - high


def _stirling(x: torch.Tensor) -> torch.Tensor:
    """ln Gamma(x) for x >= 12 by A&S 6.1.41, with (x - 1/2) ln x - x carried as a sum of two floats."""
    y = x - 0.5
    t = torch.log(x)
    p = y * t
    y_high, y_low = _split(y)
    t_high, t_low = _split(t)
    p_err = ((y_high * t_high - p) + y_high * t_low + y_low * t_high) + y_low * t_low
    s = p - x
    s_err = (p - s) - x  # Fast2Sum, since p > x from 12 on
    r = 1.0 / x
    r2 = r * r
    series = r * (1.0 / 12 - r2 * (1.0 / 360 - r2 / 1260))
    return s + (s_err + p_err + (0.9189385332046727 + series))


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def gammaln(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = torch.where(v >= 12.0, _stirling(v), torch.lgamma(v))
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(gammaln)(hold(x, "cuda"))))
