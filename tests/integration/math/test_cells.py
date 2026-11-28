"""Every cell of the math table on every device `krn.devices()` lists: a function of `krn.math` in one number type.

The cells and what each must give come from `bounds.json`, which `measure` and `ledger` generate. A cell that a target
refuses must be refused with the reason recorded for it. A cell with a bound must take the route the compiler named
when it was recorded, give no result of another kind than its reference's, and keep its error within the bound, in
units of the last place, against the same reference over the same seeded operands. Where the ledger says the bound
is conditioned, the error is counted against the larger of one unit of the result and what half a unit of each
operand moves the result by, which is the scale next to a zero of the function. A cell the ledger holds as
disputed or unmeasured must still lower. A target that the ledger has no record of is held to the same bound, and
may refuse a cell by name. A device whose key for a cell is the ledger's is skipped: the kernel is the one measured
there. `--all-cells` measures every device, and 5 of the device's own functions are measured in `f32` every session,
since a driver or a toolchain changes no key.
"""

from pathlib import Path

import pytest

import krn

# a named skip where the workspace's private benchmark harness is absent, such as the public CI: the table's timing
# protocol is kbench's
pytest.importorskip("kbench")

from .cells import Cell, Table
from .ledger import Ledger
from .measure import Measurement, Sample, stale
from .oracles import reference

LEDGER = Ledger.load()
CASES = [(function, label) for function, by_type in LEDGER.cells.items() for label in by_type]
SIGNATURES = Table().by_name
MEASUREMENT = Measurement(Sample())  # the operands the records were measured over
# measured in f32 every session, changed or not: the device's own functions answer for its driver and its
# toolchain, which no key holds
SENTINELS = frozenset({"add", "exp", "log", "sqrt", "sin"})


@pytest.fixture(scope="session")
def kernels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The directory the generated kernels of this session are written to."""
    return tmp_path_factory.mktemp("math_cells")


@pytest.fixture(scope="session")
def changed(request: pytest.FixtureRequest) -> frozenset[tuple[str, str, str]] | None:
    """The function, type and target of each cell whose key is not the ledger's.

    Among the functions this session selected, found once, in several processes. None with `--all-cells`, which
    measures every cell."""
    if request.config.getoption("--all-cells"):
        return None
    selected = (getattr(item, "callspec", None) for item in request.session.items)
    functions = sorted(
        {str(spec.params["function"]) for spec in selected if spec is not None and "function" in spec.params}
    )
    return frozenset(stale(functions, jobs=8))


@pytest.mark.parametrize(("function", "label"), CASES, ids=[f"{function}-{label}" for function, label in CASES])
def test_a_cell_of_the_math_table_keeps_its_route_and_its_bound_on_every_device(
    function: str, label: str, kernels: Path, changed: frozenset[tuple[str, str, str]] | None
) -> None:
    entry = LEDGER.cells[function][label]
    cell = Cell(SIGNATURES[function], label, kernels)
    source = reference(function, label)
    sentinel = function in SENTINELS and label == "f32"
    devices = [
        device
        for device in krn.devices()
        if changed is None or sentinel or (function, label, device.target.arch) in changed
    ]
    if not devices:
        pytest.skip("unchanged on every device since the ledger recorded it (`--all-cells` measures it again)")
    for device in devices:
        arch = device.target.arch
        record = MEASUREMENT.record(cell, device, source, timed=False)
        recorded = arch in LEDGER.targets
        if (reason := entry.refusal(arch)) is not None:
            assert (record.status, record.reason) == ("refused", reason), (arch, function, label, record.reason)
            continue
        if record.status == "refused" and not recorded:
            continue  # a target with no record may lack the type, and says so by name
        if entry.unmeasured:  # no bound yet: the cell must still be one the compiler lowers
            assert record.status != "refused", (arch, function, label, record.reason)
            continue
        assert record.status == "measured", (arch, function, label, record.status, record.reason)
        if recorded:
            assert record.route == entry.route(arch), (arch, function, label, record.route)
        assert record.wrong <= entry.wrong, (arch, function, label, record.wrong)
        error = (record.conditioned or record.worst) if entry.conditioned else record.worst
        assert error <= entry.bound, (arch, function, label, error, record.worst_at)
