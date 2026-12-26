"""krn, a typed Python kernel language.

The language loads first, down to `__version__`. The libraries after it (`hw`, `la`, `lang`, `math`, `nn`, `ops`,
`rng`) are written in krn, so they import these names and load second."""

from . import debug, log, simd
from . import types as T
from ._internals.operation import seal_all as _seal_operations
from .compiler.contract import Invariance, Reproducibility
from .errors import PerformanceWarning, PrecisionWarning
from .facts import catalog, targets
from .facts.portability import Portable
from .facts.targets import Feature, MatrixUnit
from .frontend.atomic import atomic
from .frontend.geometry import Blocks, Geometry, Items, Tiles
from .frontend.groups import block, cg, cluster, grid, thread, warp
from .frontend.iteration import items
from .frontend.kernel import (
    OUT,
    Kernel,
    kernel,
    requires,
    static_assert,
    static_warn,
    target,
)
from .frontend.memory import (
    Matrix,
    Schedule,
    Space,
    SupportsDLPack,
    Tensor,
    Tile,
    Uniform,
    Vector,
    WarpSpecialized,
    acopy,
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
    sleep,
)
from .frontend.tensor import ein
from .frontend.variants import AmbiguousVariant, Family, family
from .layout import Aligned, ColMajor, Layout, RowMajor
from .math import bitcast
from .ops.autodiff import Differentiable, differentiable
from .receipts import Receipt, ReplayMismatch, record, replay
from .runtime import host
from .runtime.api import device, devices
from .runtime.factories import asarray, full_like, ones, ones_like, tensor, zeros_like
from .runtime.settings import (
    BackendCompile,
    Cache,
    Compile,
    Dispatch,
    Errors,
    Log,
    Numerics,
    Precision,
    Run,
    Settings,
    Warn,
    config,
    configure,
)
from .tracing import (
    Branch,
    BranchCheck,
    DecisionChange,
    Execution,
    Invocation,
    ResourceCheck,
    Trace,
    TraceEvent,
    Verification,
    Watch,
    trace,
)

__version__ = "0.0.2"

from . import cache, hw, la, lang, math, nn, ops, rng
from .structure import Buffer, Decision, Structure, structure

_seal_operations()

__all__ = [
    "AUTO",
    "OUT",
    "Aligned",
    "AmbiguousVariant",
    "Auto",
    "BackendCompile",
    "Blocks",
    "Branch",
    "BranchCheck",
    "Buffer",
    "Cache",
    "ColMajor",
    "Compile",
    "Decision",
    "DecisionChange",
    "Differentiable",
    "Dispatch",
    "Errors",
    "Execution",
    "Family",
    "Feature",
    "Geometry",
    "Invariance",
    "Invocation",
    "Items",
    "Kernel",
    "Layout",
    "Log",
    "Mask",
    "Matrix",
    "MatrixUnit",
    "Numerics",
    "PerformanceWarning",
    "Portable",
    "Precision",
    "PrecisionWarning",
    "Receipt",
    "ReplayMismatch",
    "Reproducibility",
    "ResourceCheck",
    "RowMajor",
    "Run",
    "Schedule",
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
    "Uniform",
    "Vector",
    "Verification",
    "Warn",
    "WarpSpecialized",
    "Watch",
    "acopy",
    "arange",
    "asarray",
    "atomic",
    "bitcast",
    "block",
    "bounded",
    "cache",
    "catalog",
    "cg",
    "chunks",
    "cluster",
    "config",
    "configure",
    "debug",
    "device",
    "devices",
    "differentiable",
    "ein",
    "empty",
    "empty_like",
    "eye",
    "family",
    "full",
    "full_like",
    "grid",
    "host",
    "hw",
    "items",
    "kernel",
    "la",
    "lang",
    "log",
    "math",
    "nn",
    "ones",
    "ones_like",
    "ops",
    "pipelined",
    "record",
    "replay",
    "requires",
    "rng",
    "shared_array",
    "simd",
    "sleep",
    "static_assert",
    "static_warn",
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
