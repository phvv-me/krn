from kbench import setup

from tests.bench.common.py.axis_operations import check_axis


@setup
def check(data, bench, device):
    check_axis(data, bench, device, data.params["function"])
