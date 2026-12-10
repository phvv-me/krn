"""The parts of the costlier steps of an unplanned `lib.matmul(a.T, b)` at side 10 on a GPU, each timed alone over warm
calls (best of five batches): the view's transpose and the tensor around it, `choose`'s lookups and the problem's
contract, and the result's allocation."""

import logging
import time
from collections.abc import Callable

import numpy as np

import krn
from krn.compiler.contract import NumericContract
from krn.compiler.resolve import resolve
from krn.lib.candidates import Compute, Epilogue, MatmulCandidate, Operands
from krn.lib.lib import _matmul_problem, dispatcher

logging.basicConfig(level=logging.INFO, format="%(message)s")
CALLS = 5000
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(1)
a = krn.tensor(rng.random((10, 10)).astype(np.float32), device=device)
b = krn.tensor(rng.random((10, 10)).astype(np.float32), device=device)
at = a.T
dispatch = dispatcher(device.target)
out = device._empty(at.dtype, 10, 10)
problem = dispatch.resolved(
    _matmul_problem(at, b, (at.dtype, b.dtype, out.dtype), device.target, Compute.EXACT, Epilogue.NONE, None, None)
)
operands = Operands(at, b, out, None)
dispatch.choose(MatmulCandidate, problem, capturing=False, operands=operands)
choice = dispatch.choices[MatmulCandidate, problem]
view = a._view
transposed = view.transpose(None)


def best(run: Callable[[], object]) -> float:
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(CALLS):
            run()
        times.append(time.perf_counter() - start)
    device.sync()
    return min(times) / CALLS * 1e6


steps = {
    "a.T": lambda: a.T,
    "view.transpose": lambda: view.transpose(None),
    "CUDATensor(view)": lambda: type(a)(a._device, a.buffer, a.dtype, transposed, a._storage),
    "hash(view)": lambda: hash(transposed),
    "choose": lambda: dispatch.choose(MatmulCandidate, problem, capturing=False, operands=operands),
    "choices.get": lambda: dispatch.choices.get((MatmulCandidate, problem)),
    "library_preference.get": lambda: dispatch.target.library_preference.get(problem.op, ()),
    "_stored": lambda: dispatch._stored(choice, choice.eligible, problem),
    "problem.contract": lambda: problem.contract,
    "resolve(NumericContract(), req)": lambda: resolve(NumericContract(), problem.requirement),
    "NumericContract()": NumericContract,
    "hash(requirement)": lambda: hash(problem.requirement),
    "device._empty": lambda: device._empty(at.dtype, 10, 10),
}
for name, run in steps.items():
    logging.info("%-34s %6.2f us", name, best(run))
