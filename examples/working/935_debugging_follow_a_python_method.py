"""Follow a Python method into a sparse matrix product.

Milestone: 5
Topics: inspect, sys.monitoring, dispatch, replay
Needs: 800_launch_overlap_device_and_python_work
"""

import inspect
import logging
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from sys import monitoring
from types import CodeType

import numpy as np

import krn

TOOL = 3
log = logging.getLogger("projection")


@dataclass
class Projection:
    weight: krn.la.sparse.Csr

    @krn.trace("projection")
    def apply(self, x):
        return self.weight @ x


@contextmanager
def _entries(code: CodeType) -> Generator[list[str]]:
    """Count entries to one code object and release the tool on exit."""
    names: list[str] = []
    with ExitStack() as cleanup:
        monitoring.use_tool_id(TOOL, "projection")
        cleanup.callback(monitoring.free_tool_id, TOOL)
        monitoring.register_callback(TOOL, monitoring.events.PY_START, lambda fn, offset: names.append(fn.co_name))
        monitoring.set_local_events(TOOL, code, monitoring.events.PY_START)
        yield names


def _follow(apply, x):
    """Connect the host method to dispatches from its source lines."""
    args = inspect.signature(apply).bind(x)
    code = inspect.unwrap(apply).__code__
    run = krn.Trace(where=krn.Watch.caller(apply))
    with _entries(code) as starts:
        result = run.runfunc(apply, *args.args, **args.kwargs)
    assert starts == [code.co_name]
    choice = run.decision(kind="selection")
    assert choice.operation == "spmm"
    replays = run.select(krn.Watch(kind="replay", route="held"))
    log.info("%s selected %s, replay bindings %s", starts, choice.implementation, [e.binding for e in replays.events])
    return result


def _main() -> None:
    device = krn.device()
    log.info("[device %s]", device.target.arch)
    weights = np.eye(23, dtype=np.float32) * 2
    apply = Projection(krn.la.sparse.csr(device, weights)).apply
    data = np.arange(69, dtype=np.float32).reshape(23, 3)
    x = krn.tensor(data, device=device)
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        np.testing.assert_array_equal(_follow(apply, x).numpy(), data * 2)
        for _ in range(80):
            apply(x)
        other = krn.tensor(data + 1, device=device)
        np.testing.assert_array_equal(_follow(apply, other).numpy(), (data + 1) * 2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _main()
