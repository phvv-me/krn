from kbench import setup
from packed_rows import schedule
from padded_rows import padded_pack

import krn

from . import common


def gram(rows):
    return krn.la.syrk(rows)


@setup
def check(data, bench, device):
    rows = padded_pack(data, device, data.inputs[0])
    common.charge(data)
    result = bench(gram, check_scope=schedule(data))(rows)
    common.check(data, result.numpy())
