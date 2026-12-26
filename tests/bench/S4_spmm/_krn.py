from dataclasses import replace

from kbench import setup
from kbench.plugin import NamedRefusal
from packed_rows import check_output, pack, schedule

import krn
from krn.ops import NoCandidate


@setup
def check(data, bench, device):
    left, right = data.inputs
    a = pack(data, device, left, ordered=True)
    b = krn.tensor(right, device=device)
    out = krn.empty((left.shape[0], right.shape[1]), dtype=b.dtype, device=device)
    output_bytes = left.shape[0] * right.shape[1] * right.itemsize
    data.work = replace(data.work, bytes=data.storage_bytes + right.nbytes + output_bytes)
    reason = f"krn.la.spmm has no kernel that stores bf16 on {device.target.arch}"
    with NamedRefusal.on(NoCandidate, phrase="lacks bf16 storage", reason=reason):
        bench(krn.la.spmm, check_scope=schedule(data))(a, b, out=out)
    check_output(data, out.numpy())
