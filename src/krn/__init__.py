"""krn, a typed Python kernel language.

The language loads first, down to `__version__`. The libraries after it (`hw`, `la`, `lang`, `math`, `nn`, `ops`,
`rng`) are written in krn, so they import these names and load second."""

from . import debug, simd
from . import types as T
from ._internals.operation import seal_all as _seal_operations
from .compiler.contract import Invariance, Reproducibility
from .errors import PerformanceWarning, PrecisionWarning
from .facts import targets
from .facts.portability import Portable
from .facts.targets import Feature, MatrixUnit
from .frontend.atomic import atomic
from .frontend.geometry import Blocks, Geometry, Items, Tiles
from .frontend.groups import block, cg, grid, thread, warp
from .frontend.iteration import items
from .frontend.kernel import (
    Kernel,
    kernel,
    requires,
    static_assert,
    target,
)
from .frontend.memory import (
    Matrix,
    Space,
    SupportsDLPack,
    Tensor,
    Tile,
    Vector,
    arange,
    bounded,
    chunks,
    empty,
    empty_like,
    eye,
    full,
    pipelined,
    zeros,
)
from .frontend.records import AUTO, Auto, storage, struct
from .frontend.scopes import (
    Mask,
    shared_array,
)
from .layout import Layout
from .math import bitcast
from .ops.autodiff import Differentiable, differentiable
from .runtime import host
from .runtime.api import device, devices
from .runtime.factories import asarray, full_like, ones, ones_like, tensor, zeros_like
from .runtime.settings import (
    Cache,
    Dispatch,
    Errors,
    Numerics,
    Run,
    Settings,
    Warn,
    configure,
)
from .tracing import Trace, TraceEvent, trace

__version__ = "0.0.2"

from . import cache, hw, la, lang, math, nn, ops, rng
from .structure import Buffer, Decision, Structure, structure

_seal_operations()

__all__ = [
    "AUTO",
    "Auto",
    "Blocks",
    "Buffer",
    "Cache",
    "Decision",
    "Differentiable",
    "Dispatch",
    "Errors",
    "Feature",
    "Geometry",
    "Invariance",
    "Items",
    "Kernel",
    "Layout",
    "Mask",
    "Matrix",
    "MatrixUnit",
    "Numerics",
    "PerformanceWarning",
    "Portable",
    "PrecisionWarning",
    "Reproducibility",
    "Run",
    "Settings",
    "Space",
    "Structure",
    "SupportsDLPack",
    "T",
    "Tensor",
    "Tile",
    "Tiles",
    "Trace",
    "TraceEvent",
    "Vector",
    "Warn",
    "arange",
    "asarray",
    "atomic",
    "bitcast",
    "block",
    "bounded",
    "cache",
    "cg",
    "chunks",
    "configure",
    "debug",
    "device",
    "devices",
    "differentiable",
    "empty",
    "empty_like",
    "eye",
    "full",
    "full_like",
    "grid",
    "host",
    "hw",
    "items",
    "kernel",
    "la",
    "lang",
    "math",
    "nn",
    "ones",
    "ones_like",
    "ops",
    "pipelined",
    "requires",
    "rng",
    "shared_array",
    "simd",
    "static_assert",
    "storage",
    "struct",
    "structure",
    "target",
    "targets",
    "tensor",
    "thread",
    "trace",
    "warp",
    "zeros",
    "zeros_like",
]
