"""What several modules of dense and masked attention share."""

from collections.abc import Mapping

from ... import Kernel
from ...lang.nv.fragments import bfloats, halves
from ...types import Scalar
from ...types.numbers.floating import bf16, f16, f32

DEEP = 128
GRAPH = "mpsgraph"
LIFT = 15.0
LINE = 64
LN2 = 0.6931471805599453
LOG2_E = 1.4426950408889634
LOWEST = -3.4028234663852886e38
MAX_WORKSPACE = 16 << 20
MISSING = 0xFFFFFFFF
"""What `preload_key` gives for a slot without a key."""
MMA: Mapping[type[Scalar], Kernel[..., tuple[f32, f32, f32, f32]]] = {bf16: bfloats, f16: halves}
"""The product of a fragment on NVIDIA's matrix unit, for each type it takes."""
REGISTERS = "registers"
ROW_LANES = 64
RULED = ("sm_86", "sm_89", "sm_90a", "sm_120a")
"""The NVIDIA cards whose masked rows and tiles keep the rules measured before the price, until it is timed there."""
STAGED = 99 * 1024
TILE = 16
WIDE = 64
WIDEST = 128
WIDEST_ROW = 1024
"""The most features of a row that the lanes of a group hold at once."""
WORD = 4

TENSOR_ROWS = 128
TENSOR_KEYS = 32
