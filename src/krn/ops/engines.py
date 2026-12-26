"""The matrix engines of a device, asked for by name.

A device has one or more units that multiply matrices: the tensor cores of an NVIDIA GPU, the simdgroup matrix of an
Apple GPU, the Neural Accelerator in each core of an M5's, the Neural Engine beside it. `engines(device)` lists what the
device's target says it has, with the pairs of types each takes, and `matmul(a, b, engine="neural engine")` multiplies
on the one named, which is refused by name on a device that has none such or that does not take the types. `explain(a,
b, engine)` says what runs: the instruction a unit forms the product with, or the program behind it. The units a
kernel's own `@` of tiles forms products on are the same ones: this is how a host call asks for one of them, where
`la.matmul` takes the fastest.

The engines come from the target's facts (`Target.tensor_core`, `tensor_ops`, `matrix_instruction`, `libraries`), so a
unit a later device adds appears here when its facts do. krn's own product gives a pair of types to one unit: on an M5
the halves go to the Neural Accelerator and float32 to the simdgroup matrix.
"""

from collections.abc import Callable

from .._internals.dataclass import value
from ..constants import TILE_SIDE
from ..facts.targets import Apple, Dtype, MatrixUnit, Target
from ..frontend.memory import Matrix
from ..frontend.tensor import Tensor
from ..lang.apple import npu
from ..runtime.api import Device
from ..runtime.settings import Dispatch, configure
from ..types.numbers.floating import name_of
from .candidates import NoCandidate
from .product.call import matmul as library_matmul

HALVES = ("f16", "bf16")
NEURAL_ACCELERATOR = "neural accelerator"
NEURAL_ENGINE = "neural engine"


def _on_the_unit(a: Matrix, b: Matrix, out: Matrix | None) -> Tensor:
    """krn's own kernel, which forms the product on the device's matrix unit where it takes the types."""
    with configure(dispatch=Dispatch(matmul="ours")):
        return library_matmul(a, b, out=out)


@value
class Engine:
    """One matrix engine of a device: its name, the pairs of operand types it multiplies (by name, as `f16`) with the
    type each accumulates in, the types a result may have (every float where None), and the call that runs a product
    on it."""

    name: str
    vendor: str
    pairs: frozenset[tuple[str, str, str]]
    run: Callable[[Matrix, Matrix, Matrix | None], Tensor]
    results: frozenset[str] | None = None

    def takes(self, a: Matrix, b: Matrix, out: Matrix | None = None) -> bool:
        """Whether the engine multiplies `a` by `b` into `out` (or into a result of the type it would make)."""
        operands = (name_of(a.dtype), name_of(b.dtype))
        if not any(operands == (left, right) for left, right, _ in self.pairs):
            return False
        return self.results is None or out is None or name_of(out.dtype) in self.results

    def instruction(self, a: Matrix, b: Matrix, target: Target) -> str:
        """What the engine forms the product of `a` by `b` with, as its vendor writes it."""
        if self.name == NEURAL_ENGINE:
            return "a MIL matmul program, which takes the first rows of the result and MPS the rest"
        if self.name == NEURAL_ACCELERATOR:
            return f"Metal 4's matmul2d of whole {TILE_SIDE}x{TILE_SIDE} tiles"
        found = target.matrix_instruction(Dtype(name_of(a.dtype)), Dtype(name_of(b.dtype)))
        if found is not None:
            return found
        shape = "x".join(map(str, target.matrix_unit.shape or ()))
        return f"the {self.name}'s {shape} multiply-accumulate"


def engines(device: Device | None = None) -> tuple[Engine, ...]:
    """The matrix engines of `device` (the default device), as its target's facts list them."""
    target = (device or Device.current()).target
    found: list[Engine] = []
    if target.tensor_core:
        name = "simdgroup matrix" if target.matrix_unit is MatrixUnit.SIMDGROUP_8X8 else "tensor core"
        whole = frozenset(types for types in target.tensor_ops if types[0] in HALVES)
        for named, taken in ((name, target.tensor_core - whole), (NEURAL_ACCELERATOR, whole)):
            if pairs := frozenset((str(left), str(right), str(acc)) for left, right, acc in taken):
                found.append(Engine(name=named, vendor=target.vendor, pairs=pairs, run=_on_the_unit))
    if isinstance(target, Apple) and "npu" in target.libraries:
        found.append(
            Engine(
                name=NEURAL_ENGINE,
                vendor=target.vendor,
                pairs=frozenset({("f16", "f16", "f16")}),
                run=npu.matmul,
                results=frozenset({"f16"}),
            )
        )
    return tuple(found)


def _named(engine: str, a: Matrix) -> Engine:
    """The engine of `a`'s device called `engine`, or a refusal that lists the device's own."""
    listed = engines(a.device)
    if (found := next((each for each in listed if each.name == engine), None)) is not None:
        return found
    names = ", ".join(each.name for each in listed) or "none"
    raise NoCandidate(f"{a.device.target.arch} has no matrix engine called {engine!r}: it has {names}")


def matmul(a: Matrix, b: Matrix, *, engine: str, out: Matrix | None = None) -> Tensor:
    """`a @ b` on the matrix engine called `engine`, into `out` (made when none is given). Refused by name where the
    device has no such engine, or the engine does not take the types."""
    chosen = _named(engine, a)
    if not chosen.takes(a, b, out):
        pairs = ", ".join(f"{left} by {right}" for left, right, _ in sorted(chosen.pairs))
        raise NoCandidate(f"the {engine} of {a.device.target.arch} multiplies {pairs}, not {a.dtype} by {b.dtype}")
    return chosen.run(a, b, out)


def explain(a: Matrix, b: Matrix, *, engine: str) -> str:
    """What running `a @ b` on the engine called `engine` does: the engine and the instruction or program behind it."""
    chosen = _named(engine, a)
    return f"{chosen.name}: {chosen.instruction(a, b, a.device.target)}"


__all__ = ["Engine", "engines", "explain", "matmul"]
