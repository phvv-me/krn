import pkgutil
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from kbench.languages import LANGUAGES, PLANS, derived, file_of, prepared


@pytest.mark.parametrize("own", [False, True])
def test_tlx_runs_its_own_file_or_else_the_triton_one(tmp_path: Path, own: bool):
    triton, tlx = tmp_path / "_triton.py", tmp_path / "_tlx.py"
    for path in (triton, tlx) if own else (triton,):
        path.touch()
    assert file_of(tmp_path, "tlx") == (tlx if own else triton)
    assert ("tlx" in derived(triton)) is not own


def test_each_derived_language_names_a_base_of_the_registry():
    bases = {language.base for language in LANGUAGES.values()} - {None}
    assert bases <= LANGUAGES.keys()
    assert all(LANGUAGES[base].base is None for base in bases)


@pytest.mark.parametrize("name", PLANS)
def test_every_plan_class_resolves_where_its_package_is_installed(name: str):
    pytest.importorskip(name.partition(":")[0])
    assert isinstance(pkgutil.resolve_name(name), type)


def test_a_call_is_prepared_where_it_or_its_arguments_hold_a_plan():
    call = pytest.importorskip("krn.ops.product.call")
    plan = call.MatmulPlan(out=np.zeros(1), algorithm="", run=np.zeros(1).sort)

    def run():
        return plan()

    def measured():
        return run()

    held = (plan, plan.__call__, partial(plan.__call__), measured, ([plan],), {"plan": plan})
    assert all(prepared((each,)) for each in held)
    assert prepared((np.add, (np.zeros(2), {"plans": [plan]}), {}))
    assert not prepared((np.add, (np.zeros(2), np.ones(2)), {}))
