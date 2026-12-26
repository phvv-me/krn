"""A transposed shared-memory buffer handed to another jitted function aborts the compiler when it has few columns.

repro.py direct 32    loads the transposed buffer in the kernel itself
repro.py called 32    hands the same buffer to a jitted function, which loads it"""

import sys

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx


@triton.jit
def loaded(buffer):
    return tlx.local_load(buffer)


@triton.jit
def turn(source, target, called: tl.constexpr, HIGH: tl.constexpr, WIDE: tl.constexpr):
    places = tl.arange(0, HIGH)[:, None] * WIDE + tl.arange(0, WIDE)[None, :]
    buffer = tlx.local_alloc((HIGH, WIDE), tl.float16, 1)
    tlx.local_store(buffer[0], tl.load(source + places))
    turned = tlx.local_trans(buffer[0])
    value = loaded(turned) if called else tlx.local_load(turned)
    tl.store(target + tl.arange(0, WIDE)[:, None] * HIGH + tl.arange(0, HIGH)[None, :], value)


form, high, wide = sys.argv[1], 128, int(sys.argv[2])
source = torch.randn((high, wide), device="cuda", dtype=torch.float16)
target = torch.zeros((wide, high), device="cuda", dtype=torch.float16)
turn[(1,)](source, target, form == "called", high, wide)
print(form, wide, "right:", torch.equal(target, source.T))
