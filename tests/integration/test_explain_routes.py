"""`explain` gives one route row per operation call, from the lowering table: `native` when a printed name is emitted,
`built` when a row builds IR for the printer, `composed` when a body of krn code is expanded. Every call of the kernel
has its row, nested calls included, on every device `krn.devices()` lists."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.facts.targets import CPU, Apple
from krn.runtime.host import Device


@kernel
def three_calls(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i], method="native") + math.rsqrt(x[i]) + math.sqrt(x[i])


def _routes(device: Device) -> list[tuple[str, str, str]]:
    x = np.ones(8, np.float32)
    explanation = three_calls[device].explain(x, np.zeros_like(x), launch=Items(x.size))
    return [(value, reason, label) for label, value, reason in explanation.decisions if label.startswith("route ")]


def test_every_call_has_a_route_row_on_every_device() -> None:
    for device in krn.devices():
        rows = _routes(device)
        names = [value.split(" ")[0] for value, _, _ in rows]
        assert names[:3] == ["exp", "rsqrt", "sqrt"], rows  # capture order; a nested call follows its caller
        for value, reason, _ in rows:
            assert value.split(" ")[1] in {"(native)", "(built)", "(composed)"}, value
            assert device.target.arch in reason, reason


def test_the_route_kind_follows_the_lowering_table_on_each_device() -> None:
    for device in krn.devices():
        kinds = {value.split(" ")[0]: value.split(" ")[1] for value, _, _ in _routes(device)}
        if isinstance(device.target, Apple):
            assert kinds["exp"] == "(native)", kinds
            assert kinds["rsqrt"] == "(built)" and kinds["sqrt"] == "(built)", kinds
        if isinstance(device.target, CPU):
            assert kinds["exp"] == "(native)", kinds  # the host C library's exp
            assert kinds["sqrt"] == "(built)", kinds  # the host's llvm.sqrt, a row that builds IR for the printer
            assert kinds["rsqrt"] == "(composed)", kinds  # 1 / sqrt(x) is a krn body


def test_the_native_row_names_the_printed_symbol() -> None:
    for device in krn.devices():
        reasons = {value.split(" ")[0]: reason for value, reason, _ in _routes(device)}
        if isinstance(device.target, Apple):
            assert "emitted as air.exp.f32" in reasons["exp"], reasons
        if isinstance(device.target, CPU):
            assert "emitted as expf" in reasons["exp"], reasons
