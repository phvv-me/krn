import pytest

torch = pytest.importorskip("torch")
torch_ops = pytest.importorskip("krn.ops.torch_ops")

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def scale_add(x: torch.Tensor, y: torch.Tensor, a: float) -> torch.Tensor:
    return a * x + y


def add_into(x: torch.Tensor, y: torch.Tensor) -> None:
    x.add_(y)


def square(x: torch.Tensor) -> torch.Tensor:
    return x * x


def square_grad(grad: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor]:
    return (2 * grad * x,)


OP_SCALE_ADD = torch_ops.register("interop_scale_add", scale_add)
OP_ADD_INTO = torch_ops.register("interop_add_into", add_into, mutates=("x",))
OP_SQUARE = torch_ops.register("interop_square", square)
torch_ops.register_autograd("interop_square", square_grad)


@pytest.mark.parametrize("device", DEVICES)
def test_a_fresh_output_operator_passes_opcheck(device: str) -> None:
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    y = torch.ones(2, 3, dtype=torch.float32, device=device)
    torch.library.opcheck(torch.ops.krn.interop_scale_add.default, (x, y, 2.0))
    torch.testing.assert_close(OP_SCALE_ADD(x, y, 2.0), 2.0 * x + y)
