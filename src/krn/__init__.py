from . import debug, log, simd
from . import types as T
from ._internals.operation import seal_all as _seal_operations
from .compiler.contract import Invariance, Reproducibility
from .errors import PerformanceWarning, PrecisionWarning
from .facts import catalog, targets
from .facts.portability import Portable
from .facts.targets import Feature, MatrixUnit
from .frontend import rng
from .frontend.atomic import atomic
from .frontend.blocks import block_op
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
    PingPong,
    QMatrix,
    QTile,
    Schedule,
    Space,
    SupportsDLPack,
    Tensor,
    Tile,
    Uniform,
    Vector,
    WarpSpecialized,
    arange,
    bounded,
    chunks,
    copy,
    empty,
    empty_like,
    eye,
    full,
    pipelined,
    zeros,
)
from .frontend.records import AUTO, Auto, Const, struct
from .frontend.scopes import (
    Mask,
    shared_array,
    sleep,
)
from .frontend.tensor import ein
from .frontend.variants import AmbiguousVariant, Family, family
from .layout import Aligned, ColMajor, Layout, RowMajor
from .lib import lib
from .lib.autodiff import Differentiable, differentiable
from .math import bitcast
from .receipts import Receipt, ReplayMismatch, record, replay
from .runtime import host
from .runtime.api import device, devices
from .runtime.factories import asarray, full_like, ones, ones_like, tensor, zeros_like
from .runtime.settings import (
    BackendCompile,
    Cache,
    Compile,
    Errors,
    Lib,
    Log,
    Numerics,
    Precision,
    Run,
    Settings,
    Warn,
    config,
    configure,
)

# isort: split
from . import la

__version__ = "0.0.1"

_seal_operations()

__all__ = [
    "AUTO",
    "OUT",
    "Aligned",
    "AmbiguousVariant",
    "Auto",
    "BackendCompile",
    "Blocks",
    "Cache",
    "ColMajor",
    "Compile",
    "Const",
    "Differentiable",
    "Errors",
    "Family",
    "Feature",
    "Geometry",
    "Invariance",
    "Items",
    "Kernel",
    "Layout",
    "Lib",
    "Log",
    "Mask",
    "Matrix",
    "MatrixUnit",
    "Numerics",
    "PerformanceWarning",
    "PingPong",
    "Portable",
    "Precision",
    "PrecisionWarning",
    "QMatrix",
    "QTile",
    "Receipt",
    "ReplayMismatch",
    "Reproducibility",
    "RowMajor",
    "Run",
    "Schedule",
    "Settings",
    "Space",
    "SupportsDLPack",
    "T",
    "Tensor",
    "Tile",
    "Tiles",
    "Uniform",
    "Vector",
    "Warn",
    "WarpSpecialized",
    "arange",
    "asarray",
    "atomic",
    "bitcast",
    "block",
    "block_op",
    "bounded",
    "catalog",
    "cg",
    "chunks",
    "cluster",
    "config",
    "configure",
    "copy",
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
    "items",
    "kernel",
    "la",
    "lib",
    "log",
    "ones",
    "ones_like",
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
    "struct",
    "target",
    "targets",
    "tensor",
    "thread",
    "warp",
    "zeros",
    "zeros_like",
]
