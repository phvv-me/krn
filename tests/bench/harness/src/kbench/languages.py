"""The languages a benchmark version can be written in, the kind of each, the clock that times it, the probe that reads
where its calls ran, the device it is expected to run on and the hook that returns its framework's memory after each
item. A kernel language writes the device code and is compared for size. A library language calls someone else's
kernels, so it is a speed reference, never a size competitor."""

import inspect
import os
import pkgutil
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import field
from enum import StrEnum, auto
from functools import partial
from importlib import metadata
from pathlib import Path
from types import FunctionType, MethodType

from ._values import value
from .placement import CUDA_ARRAY, JAX, MLX, NO_PROBE, NUMPY, TAICHI, TORCH, WARP, Probe, RanOn

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

try:
    import jax.extend.backend as jax_backend
except ImportError:
    jax_backend = None


class Kind(StrEnum):
    KERNEL = auto()
    LIBRARY = auto()


class Clock(StrEnum):
    """What times a language's calls. Every clock reads the host time of a synchronized call, so the rows of one run are
    comparable: `DEVICE` synchronizes the host's device timer, shared by every language on the host, and it waits on the
    queue that timer owns. `TORCH` is the same timer, but the call waits on torch's own queue, which the device timer
    does not see, and `MLX` waits on MLX's stream the same way. `CPU` is the host clock of a call that returns once its
    work is done, as NumPy's and numba's on the CPU do. `KRN` synchronizes krn's own device timer, which only krn's host
    has; its device counters are profile fields under `--bench-profile`, never the ranking clock. `CHILD` is the clock
    of a child process that times each call and answers on a pipe, so the host of that child opens the callee."""

    CPU = auto()
    DEVICE = auto()
    TORCH = auto()
    MLX = auto()
    KRN = auto()
    CHILD = auto()


class UnknownLanguage(LookupError):
    """A language name the registry does not list."""


def _release_nothing() -> None:
    """A framework that keeps no pool past its calls, so there is nothing to return."""


def _release_cupy() -> None:
    """Return CuPy's device and pinned memory pools to the driver, which hold blocks for the session otherwise."""
    if (cupy := sys.modules.get("cupy")) is not None:
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()


def _release_jax() -> None:
    """Drop JAX's compiled programs, delete its live arrays and clear its backend. XLA's allocator keeps the device
    memory of a client's pool until the client goes, so only a new client returns it to the driver for the next item."""
    if (jax := sys.modules.get("jax")) is not None and jax_backend is not None:
        jax.clear_caches()
        for array in jax.live_arrays():
            array.delete()
        jax_backend.clear_backends()


def _release_numba_cuda() -> None:
    """Free the device memory Numba-CUDA-MLIR holds for deallocations it has deferred to its next launch.

    Only on a machine with a CUDA device: without one there is no context to clear."""
    if (cuda := sys.modules.get("numba_cuda_mlir.cuda")) is not None and cuda.is_available():
        cuda.current_context().deallocations.clear()


@value
class Language:
    """A benchmark language: its kind, the clock that synchronizes around its calls and the probe that reads where they
    ran. `expected`
    is the device it runs on, and `expected_on` maps a machine vendor to another device where the language differs.
    `release` returns the memory of its framework once an item of this language has run, so the next item starts empty.
    `variant_of` names the language this one is a second version of (a fast, tuned or compiled form). A variant is
    measured and timed as its own row, and is never ranked against its base: the size entry of a language is its own
    `_<language>.py` file, and a variant's size is reported beside it. `derive` names, as `module:function`, the
    transform that makes a variant from its base's file (`kbench.derive`), so the variant has no file: its items are the
    base file's tests with the benched callable transformed, and its sizes are the base file's. `compiles` names the
    language whose files this one's compiler takes too, as TLX's takes Triton's, so an example without a file of this
    language runs that one's. `needs` names the distribution an environment holds to run such a file as this language.
    """

    kind: Kind
    clock: Clock = Clock.DEVICE
    expected: RanOn = RanOn.GPU
    expected_on: Mapping[str, RanOn] = field(default_factory=dict)
    probe: Probe = NO_PROBE
    release: Callable[[], None] = _release_nothing
    variant_of: str | None = None
    derive: str | None = None
    compiles: str | None = None
    needs: str | None = None

    @property
    def base(self) -> str | None:
        """The language whose file this one's version comes from where the example has none of its own."""
        return self.variant_of if self.derive is not None else self.compiles

    def expected_for(self, vendor: str) -> RanOn:
        """The device this language runs on for a machine of `vendor`."""
        return self.expected_on.get(vendor, self.expected)

    def missing(self) -> str | None:
        """Why this environment cannot run the language, None where it can."""
        if self.needs is None:
            return None
        try:
            metadata.version(self.needs)
        except metadata.PackageNotFoundError:
            return f"{self.needs} is not installed in this environment"
        return None


LANGUAGES: dict[str, Language] = {
    "krn": Language(kind=Kind.KERNEL, clock=Clock.KRN),
    "triton": Language(kind=Kind.KERNEL, clock=Clock.TORCH, probe=TORCH, needs="triton"),
    "tlx": Language(kind=Kind.KERNEL, clock=Clock.TORCH, probe=TORCH, compiles="triton", needs="fbtriton"),
    "cuda": Language(kind=Kind.KERNEL, probe=CUDA_ARRAY, release=_release_numba_cuda),
    "cute": Language(kind=Kind.KERNEL, probe=TORCH),
    "cutile": Language(kind=Kind.KERNEL, probe=TORCH),
    "tilelang": Language(kind=Kind.KERNEL, probe=TORCH),
    "tilus": Language(kind=Kind.KERNEL, probe=TORCH),
    "helion": Language(kind=Kind.KERNEL, probe=TORCH),
    "mojo": Language(kind=Kind.KERNEL, clock=Clock.CHILD),
    "julia": Language(kind=Kind.KERNEL, clock=Clock.CHILD),
    "pallas": Language(kind=Kind.KERNEL, probe=JAX, release=_release_jax),
    "taichi": Language(kind=Kind.KERNEL, probe=TAICHI),
    "warp": Language(kind=Kind.KERNEL, probe=WARP, expected_on={"apple": RanOn.CPU}),
    "numba": Language(kind=Kind.KERNEL, clock=Clock.CPU, expected=RanOn.CPU, probe=NUMPY),
    "cupy": Language(kind=Kind.LIBRARY, probe=CUDA_ARRAY, release=_release_cupy),
    "jax": Language(kind=Kind.LIBRARY, probe=JAX, expected_on={"apple": RanOn.CPU}, release=_release_jax),
    "mlx": Language(kind=Kind.LIBRARY, clock=Clock.MLX, probe=MLX),
    "numpy": Language(kind=Kind.LIBRARY, clock=Clock.CPU, expected=RanOn.CPU, probe=NUMPY),
    "torch": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "nvmath": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "nvmath_syrkx": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH, variant_of="nvmath"),
    "nvmath_batched": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH, variant_of="nvmath"),
    "nvmath_repeatable": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH, variant_of="nvmath"),
    "flex_attention": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "quack": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "quack_symmetric": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH, variant_of="quack"),
    "flash_attn1": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "flash_attn2": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "flash_attn3": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "flash_attn4": Language(kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH),
    "torch_compile": Language(
        kind=Kind.LIBRARY, clock=Clock.TORCH, probe=TORCH, variant_of="torch", derive="kbench.derive:torch_compile"
    ),
    "triton_autotune": Language(kind=Kind.KERNEL, clock=Clock.TORCH, probe=TORCH, variant_of="triton", needs="triton"),
    "helion_autotune": Language(kind=Kind.KERNEL, clock=Clock.TORCH, probe=TORCH, variant_of="helion"),
}
PLANS = (
    "krn.ops.product.plan:MatmulPlan",
    "krn.ops.graph:GraphPlan",
    "krn.runtime.api:Graph",
    "nvmath.linalg.advanced:Matmul",
    "torch.cuda:CUDAGraph",
)
PLAN_DEPTH = 3
RENAMED = {"krn_kernel": "krn", "krn_library": "krn", "krn_autotune": "krn"}


def get(name: str) -> Language:
    """The language `name` names. A name the registry does not list is refused by name, with what to do instead."""
    try:
        return LANGUAGES[name]
    except KeyError:
        raise UnknownLanguage(
            f"{name!r} is not a benchmark language: list it in LANGUAGES in kbench/languages.py with its kind, "
            "or rename the file"
        ) from None


def derived(version: Path) -> list[str]:
    """The languages that run an example from the file `version`, without a file of their own."""
    base = language_of(version)
    return [
        name
        for name, language in LANGUAGES.items()
        if language.base == base and not version.with_name(f"_{name}.py").is_file()
    ]


def file_of(folder: Path, name: str) -> Path:
    """The file the language `name` runs for the example in `folder`: its own, else its base's."""
    own, base = folder / f"_{name}.py", get(name).base
    return own if base is None or own.is_file() else folder / f"_{base}.py"


def is_ours(name: str) -> bool:
    """Whether the language or version `name` (`language@environment`) is krn's own.

    krn's side is the one a comparison speaks for."""
    return name.startswith("krn")


def language_of(version: Path) -> str:
    """The language a version file is written in: its name without the underscore that opens it."""
    return version.stem.removeprefix("_")


def prepared[T](values: Iterable[T]) -> bool:
    """Whether `values`, a benched callable and its arguments, hold a plan of a class `PLANS` names.

    A plan counts as itself, or within a function's closure and the globals its code names, a bound method's instance,
    a partial's function and arguments, or the items of a tuple, list or dict, `PLAN_DEPTH` levels down. A class is
    read only once its module was imported, since no plan of it exists before."""
    kinds = tuple(pkgutil.resolve_name(name) for name in PLANS if name.partition(":")[0] in sys.modules)
    return any(_holds(value, kinds, PLAN_DEPTH) for value in values)


def _holds[T](value: T, kinds: tuple[type, ...], depth: int) -> bool:
    if isinstance(value, kinds):
        return True
    match value:
        case _ if not depth:
            return False
        case FunctionType():
            try:
                names = inspect.getclosurevars(value)
            except ValueError:
                return False
            inner = (*names.nonlocals.values(), *names.globals.values())
        case MethodType():
            inner = (value.__self__, value.__func__)
        case partial():
            inner = (value.func, *value.args, *value.keywords.values())
        case tuple() | list():
            inner = tuple(value)
        case dict():
            inner = tuple(value.values())
        case _:
            return False
    return any(_holds(each, kinds, depth - 1) for each in inner)
