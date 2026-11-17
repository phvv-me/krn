"""The torch adapter, checked against torch 2.15 on every device it admits here: CPU and, where torch has it, MPS.

`krn.lib.torch_ops.register` binds an operator to `torch.library.custom_op`: its schema, its admission (devices, one
device, contiguous), its fake implementation for `torch.compile`, its write guard, and `register_autograd`. The bodies
below are torch operations, since the adapter runs its body on fake tensors too, and what is checked is the contract:
`torch.library.opcheck` on a fresh-output and an in-place operator, the refusals by name, a missing backward, a
gradient checked against finite differences, a compiled forward that agrees with the eager one, and an injected failure
that reaches the caller through `boundary` before a consumer, while a consumer that skips `boundary` reads the output
unchecked (the adapter does not call it, by design)."""

import pytest

torch = pytest.importorskip("torch")  # a named skip where torch is absent, such as the card environments

from krn.lib import torch_ops  # noqa: E402 - imports torch, so it follows the named skip above

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def scale_add(x: torch.Tensor, y: torch.Tensor, a: float) -> torch.Tensor:
    return a * x + y


def add_into(x: torch.Tensor, y: torch.Tensor) -> None:
    x.add_(y)


def square(x: torch.Tensor) -> torch.Tensor:
    return x * x


def square_grad(grad: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor]:
    return (2 * grad * x,)


def checked(x: torch.Tensor, out: torch.Tensor, flag: torch.Tensor) -> None:
    out.copy_(x)
    if bool((x < 0).any()):
        flag.fill_(1.0)


def sneaky_write(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    b.add_(a)  # writes b, which the schema does not name: the guard must refuse it before the write
    return a.clone()


OP_SCALE_ADD = torch_ops.register("interop_scale_add", scale_add)
OP_SNEAKY_WRITE = torch_ops.register("interop_sneaky_write", sneaky_write)
OP_ADD_INTO = torch_ops.register("interop_add_into", add_into, mutates=("x",))
OP_SQUARE = torch_ops.register("interop_square", square)
torch_ops.register_autograd("interop_square", square_grad)
OP_SQUARE_NO_GRAD = torch_ops.register("interop_square_no_grad", square)
OP_CHECKED = torch_ops.register("interop_checked", checked, mutates=("out", "flag"))


@pytest.mark.parametrize("device", DEVICES)
def test_a_fresh_output_operator_passes_opcheck(device: str) -> None:
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    y = torch.ones(2, 3, dtype=torch.float32, device=device)
    torch.library.opcheck(torch.ops.krn.interop_scale_add.default, (x, y, 2.0))
    torch.testing.assert_close(OP_SCALE_ADD(x, y, 2.0), 2.0 * x + y)


@pytest.mark.parametrize("device", DEVICES)
def test_an_in_place_operator_passes_opcheck_and_writes_the_named_input(device: str) -> None:
    x = torch.zeros(4, dtype=torch.float32, device=device)
    y = torch.arange(4, dtype=torch.float32, device=device)
    torch.library.opcheck(torch.ops.krn.interop_add_into.default, (x, y))
    OP_ADD_INTO(x, y)
    torch.testing.assert_close(x, y)


@pytest.mark.parametrize("device", DEVICES)
def test_a_write_to_an_input_the_schema_does_not_name_is_refused(device: str) -> None:
    a = torch.ones(4, dtype=torch.float32, device=device)
    b = torch.zeros(4, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="does not name"):
        OP_SNEAKY_WRITE(a, b)
    assert not b.any(), "the refused write must not have happened"


@pytest.mark.parametrize("device", DEVICES)
def test_a_non_contiguous_input_is_refused_before_the_body_runs(device: str) -> None:
    x = torch.arange(8, dtype=torch.float32, device=device)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        OP_SQUARE(x)


def test_a_device_outside_the_admitted_list_is_refused_before_the_body_runs() -> None:
    x = torch.zeros(4, dtype=torch.float32, device="meta")
    with pytest.raises(NotImplementedError, match="runs on cpu, cuda, mps"):
        OP_SQUARE(x)


@pytest.mark.parametrize("device", DEVICES)
def test_a_missing_backward_is_refused_by_torch(device: str) -> None:
    x = torch.ones(3, dtype=torch.float32, device=device, requires_grad=True)
    out = OP_SQUARE_NO_GRAD(x)
    with pytest.raises(RuntimeError, match="no autograd formula was registered"):
        out.sum().backward()


@pytest.mark.parametrize("device", DEVICES)
def test_the_registered_backward_agrees_with_finite_differences(device: str) -> None:
    # CPU checks in float64, where gradcheck is exact. MPS has no float64, so there the same central differences run
    # in float32 with a step and a tolerance that float32 can hold.
    if device == "cpu":
        x = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(OP_SQUARE, (x,), eps=1e-6, atol=1e-5)
        return
    x = torch.linspace(-1.0, 1.0, 5, dtype=torch.float32, device=device, requires_grad=True)
    OP_SQUARE(x).sum().backward()
    step = 1e-2
    numeric = ((OP_SQUARE(x.detach() + step) - OP_SQUARE(x.detach() - step)) / (2 * step)).cpu()
    torch.testing.assert_close(x.grad.cpu(), numeric, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_a_compiled_forward_agrees_with_the_eager_forward(device: str) -> None:
    x = torch.linspace(-2.0, 2.0, 16, dtype=torch.float32, device=device)
    y = torch.linspace(1.0, 3.0, 16, dtype=torch.float32, device=device)
    eager = OP_SCALE_ADD(x, y, 0.5)
    compiled = torch.compile(lambda a, b: OP_SCALE_ADD(a, b, 0.5), fullgraph=True)(x, y)
    torch.testing.assert_close(compiled, eager)


@pytest.mark.parametrize("device", DEVICES)
def test_an_injected_failure_reaches_the_caller_through_boundary_before_the_consumer(device: str) -> None:
    x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    flag = torch.zeros((), dtype=torch.float32, device=device)
    OP_CHECKED(x, out, flag)
    with pytest.raises(ValueError, match="negative"):
        torch_ops.boundary(flag, ValueError("negative input reached krn::interop_checked"))


@pytest.mark.parametrize("device", DEVICES)
def test_a_consumer_that_skips_boundary_reads_the_output_unchecked(device: str) -> None:
    x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    flag = torch.zeros((), dtype=torch.float32, device=device)
    OP_CHECKED(x, out, flag)
    assert float(flag) == 1.0  # the failure is recorded ...
    assert out.sum().item() == pytest.approx(2.0)  # ... and the plain consumer reads the output without raising
