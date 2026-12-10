"""The steps of one unplanned `lib.matmul(a.T, b)` at side 10 on a GPU, each timed alone over warm calls (best of five
batches): what each part of the call costs in microseconds, without a profiler's inflation."""

import logging
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import lib
from krn.compiler.resolve import resolve
from krn.lib.candidates import Compute, Epilogue, MatmulCandidate, Operands
from krn.lib.lib import _call_device, _matmul_problem, dispatcher, multiplied
from krn.runtime.api import current_stream

logging.basicConfig(level=logging.INFO, format="%(message)s")
CALLS = 5000
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(1)
a = krn.tensor(rng.random((10, 10)).astype(np.float32), device=device)
b = krn.tensor(rng.random((10, 10)).astype(np.float32), device=device)
at = a.T
stream = current_stream.get() or device.default_stream
dispatch = dispatcher(device.target)
out = device._empty(at.dtype, 10, 10)
problem = _matmul_problem(
    at, b, (at.dtype, b.dtype, out.dtype), device.target, Compute.EXACT, Epilogue.NONE, None, None
)
resolved = dispatch.resolved(problem)
operands = Operands(at, b, out, None)
plan = lib.plan_matmul(at, b)


def best(run: Callable[[], object]) -> float:
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(CALLS):
            run()
        device.sync()
        times.append(time.perf_counter() - start)
    return min(times) / CALLS * 1e6


steps = {
    "whole lib.matmul(a.T, b)": lambda: lib.matmul(a.T, b),
    "lib.matmul(at, b), view held": lambda: lib.matmul(at, b),
    "plan()": plan,
    "a.T": lambda: a.T,
    "_call_device": lambda: _call_device(at, b, None, None),
    "device._empty": lambda: device._empty(at.dtype, 10, 10),
    "_matmul_problem": lambda: _matmul_problem(
        at, b, (at.dtype, b.dtype, out.dtype), device.target, Compute.EXACT, Epilogue.NONE, None, None
    ),
    "dispatcher(target)": lambda: dispatcher(device.target),
    "dispatch.resolved": lambda: dispatch.resolved(problem),
    "resolve(scope, None)": lambda: resolve(dispatch.scope, None),
    "hash(resolved problem)": lambda: hash(resolved),
    "General._site": lambda: multiplied._site(operands, resolved, stream),
    "dispatch.choose": lambda: dispatch.choose(MatmulCandidate, resolved, capturing=False, operands=operands),
    "dispatch.launch": lambda: dispatch.launch(MatmulCandidate, resolved, operands, stream),
    "General call (multiplied)": lambda: multiplied(operands, resolved, stream),
}
for name, run in steps.items():
    logging.info("%-32s %6.2f us", name, best(run))
