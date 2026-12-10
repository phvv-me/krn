import pkgutil
from functools import partial

import numpy as np
import pytest

from kbench.languages import PLANS, prepared


@pytest.mark.parametrize("name", PLANS)
def test_every_plan_class_resolves_where_its_package_is_installed(name: str):
    pytest.importorskip(name.partition(":")[0])
    assert isinstance(pkgutil.resolve_name(name), type)


def test_a_call_is_prepared_where_it_or_its_arguments_hold_a_plan():
    graph = pytest.importorskip("krn.lib.graph")
    plan = graph.GraphPlan(outputs=(), run=np.zeros(1).sort)

    def run():
        return plan()

    def measured():
        return run()

    held = (plan, plan.__call__, partial(plan.__call__), measured, ([plan],), {"plan": plan})
    assert all(prepared((each,)) for each in held)
    assert prepared((np.add, (np.zeros(2), {"plans": [plan]}), {}))
    assert not prepared((np.add, (np.zeros(2), np.ones(2)), {}))
