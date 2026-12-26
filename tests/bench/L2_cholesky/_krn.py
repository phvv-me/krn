from kbench import setup

import krn
from krn import la

from . import common


@setup
def check(data, bench, device):
    a = krn.tensor(common.matrix(*data.inputs), device=device)
    common.check(data, bench(la.cholesky)(a).numpy())
