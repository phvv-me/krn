from ...frontend.declarations import native_only
from ...types.numbers.floating import f32
from .cooperative import CooperativeTensor as CooperativeTensor
from .cooperative import matmul2d_m16 as matmul2d_m16
from .cooperative import matmul2d_m16_add as matmul2d_m16_add
from .cooperative import matmul2d_m16_max_rows as matmul2d_m16_max_rows
from .cooperative import matmul2d_m16_place as matmul2d_m16_place
from .cooperative import matmul2d_m16_sum_rows as matmul2d_m16_sum_rows


def fast_exp2(x: f32) -> f32:
    """`2**x` by Metal's fast form of `exp2`. Apple GPUs; `krn.math.exp2` picks it."""
    native_only("fast_exp2")
