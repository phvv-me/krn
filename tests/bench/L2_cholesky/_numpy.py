import numpy as np
from kbench import setup

from . import common


@setup
def check(data, bench):
    common.check(data, bench(np.linalg.cholesky)(common.matrix(*data.inputs)))
