"""The stored accuracy figures, checked as one structure over the operation rows (the structural case of num-accuracy).

The contract lives in the Approximation objects (operation.py: accuracy, relaxation, ulp, sample); there is no separate
table. The measurements are made by test_ulp_accuracy: N4 checks each fast form against its stored figure on every
device, and N5 each strict libm function against its stated figure. This file adds three checks that those do not make:

(a) every row states its accuracy, and every stated figure is a finite number with a sample description;
(b) every stated figure belongs to a fast name that N4 measures, so no figure escapes the measurement;
(c) the explain row of each operation names its route on every device: native, composed, or fallback (the exact
    implementation, named in the decisions).
"""

import math

import numpy as np

import krn
from krn import types as T
from krn._internals.operation import _APPROXIMATIONS
from krn.errors import TargetError
from tests.integration.test_ulp_accuracy import BINARY, FAST, LIBM, STRICT

# krn's routes (lowering_kind: native, built, composed), and the fallback that a fast row names when it resolves to the
# exact form
ROUTES = ("(native)", "(built)", "(composed)", "exact implementation used")


def test_every_row_states_its_accuracy_and_every_figure_is_a_number_with_its_sample() -> None:
    assert _APPROXIMATIONS, "no fast row states an accuracy"
    for (name, dialect), row in _APPROXIMATIONS.items():
        assert row.accuracy.strip(), (name, dialect)
        if row.ulp is None:
            continue
        assert isinstance(row.ulp, float) and math.isfinite(row.ulp) and row.ulp > 0.0, (name, dialect, row.ulp)
        assert row.sample.strip(), (name, dialect, "a figure without the sample it was measured on")


def test_every_stated_figure_belongs_to_a_fast_name_that_test_ulp_accuracy_measures() -> None:
    for (name, dialect), row in _APPROXIMATIONS.items():
        if row.ulp is not None:
            assert name.removeprefix("fast.") in FAST, (name, dialect, "a figure no measurement checks")


def route_named(explanation) -> str:
    return " ".join(part for row in explanation.decisions for part in row)


def test_every_operation_names_its_route_in_explain_on_every_device() -> None:
    xs = np.linspace(0.25, 2.0, 64, dtype=np.float32)
    ys = np.linspace(1.0, 3.0, 64, dtype=np.float32)
    for device in krn.devices():
        for kernels in (FAST, {name: STRICT[name] for name in LIBM}):
            for name, kern in kernels.items():
                args = (xs, ys)[: 2 if name in BINARY else 1]
                out = krn.empty(xs.size, dtype=T.f32, device=device)
                try:
                    explanation = kern.explain(*(krn.tensor(a, device=device) for a in args), out)
                except TargetError as error:
                    assert name in str(error) and "Instead:" in str(error), str(error)
                    continue
                decided = route_named(explanation)
                assert any(route in decided for route in ROUTES), (name, device.target.arch, decided)
