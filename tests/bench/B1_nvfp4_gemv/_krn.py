"""NVFP4 GEMV in krn, the decoded product: an output a thread, each byte of the row and of the vector decoded to two
float32 values through the table of the 16 E2M1 values, multiplied by both E4M3 scales of its run and summed in float32,
float16 out. A stand-in until krn's NVFP4 product through `mma.sync ... kind::mxf4nvf4` lands: its time is not the
NVFP4 lane's result."""

from kbench import setup

import krn
from krn import T, items, kernel
from tests.bench.B1_nvfp4_gemv.common import E2M1, e4m3

PAIRS = 8  # the bytes of a run of 16 codes


@kernel
def gemv(a, b, sa, sb, table, out):
    for n, i in items(out):
        total = T.f32(0)
        for j in range(a.shape[2]):
            x, y = a[n, i, j], b[n, j]
            pair = table[x & 15] * table[y & 15] + table[x >> 4] * table[y >> 4]
            total += pair * sa[n, i, j // PAIRS] * sb[n, j // PAIRS]
        out[n, i] = total.to(T.f16)


@setup
def check(data, bench, device):
    a, b, sa, sb = data.inputs
    held = [krn.tensor(x, device=device) for x in (a, b, e4m3(sa), e4m3(sb), E2M1)]
    out = krn.empty(a.shape[:2], dtype=T.f16, device=device)
    bench(gemv)(*held, out)
    data.check(out.numpy())
