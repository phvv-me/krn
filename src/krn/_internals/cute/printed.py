from ..dataclass import value
from .bounds import Bound


@value
class Printed:
    name: str
    text: str
    params: tuple[tuple[str, str], ...]
    block: tuple[int, int, int]
    bounds: tuple[Bound, ...]

    def module(self, grid: tuple[int, int, int]) -> str:
        """The kernel text followed by `<name>_launch`, a jit function that launches the kernel for `grid`."""
        signature = ", ".join([f"{name}: {kind}" for name, kind in self.params] + ["stream: CUstream"])
        call = ", ".join(name for name, _ in self.params)
        return (
            f"{self.text}\n\n@cute.jit\ndef {self.name}_launch({signature}):\n"
            f"    {self.name}({call}).launch(grid={grid}, block={self.block}, stream=stream)\n"
        )
