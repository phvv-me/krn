from operator import matmul

from kbench import setup
from kbench.plugin import NamedRefusal
from packed_rows import check_output, pack, schedule

import krn
from krn.la import NM, Symmetric
from krn.ops import NoCandidate

from . import common


@setup
def check(data, bench, device):
    left, right = data.inputs
    a = pack(data, device, left)
    common.charge(data)
    if isinstance(a, Symmetric):
        check_output(data, bench(matmul)(a, krn.tensor(right, device=device)).numpy())
        return
    paired = isinstance(a, NM)
    b = krn.tensor(common.whole_columns(right) if paired else right, device=device)
    out = krn.empty((left.shape[0], b.shape[1]), dtype=b.dtype, device=device)
    reason = f"krn.la.spmm has no kernel that stores bf16 on {device.target.arch}"
    with NamedRefusal.on(NoCandidate, phrase="lacks bf16 storage", reason=reason):
        bench(krn.la.spmm, check_scope=None if paired else schedule(data))(a, b, out=out)
    check_output(data, out.numpy()[:, : right.shape[1]])
