"""krn.gpu: one typed Python language for NVIDIA, AMD, Apple and CPU kernels.

The root holds the kernel language itself. Everything else is grouped:

    T          element types, type selectors, limits  T.f16, T.fp.mmax(16), T.acc(T.f16), T.info(T.f16).max
    host       devices, streams, graphs, settings    host.Device.current(), host.Settings
    device     the default device, or one by index  krn.device(), krn.device(1)
    devices    each device krn can launch on         tuple(krn.devices())
    debug      breakpoints, artifacts, attach        debug.attach(pid), debug.CUDAGdb()
    catalog    every intrinsic per vendor            catalog.BY_NAME["warp.ballot"].lowers(target)
    targets    the hardware tables                   targets.NV, targets.Target.of("sm_100a")
    quantization block-scaled number formats         quantization.NVFP4(), QMatrix
    linalg     dense and sparse linear algebra       linalg.tril_half_diagonal(tile), linalg.sparse
    lib        vendor libraries behind plain calls   lib.matmul(a, b)
    log        kernel logging and its levels         log.get("saxpy")
"""

from krn import debug, linalg, log, simd
from krn import types as T
from krn._internals.operation import seal_all as _seal_operations
from krn.compiler.contract import Invariance, Reproducibility
from krn.errors import PerformanceWarning, PrecisionWarning
from krn.facts import catalog, targets
from krn.facts.portability import Portable
from krn.facts.targets import Feature
from krn.frontend import rng
from krn.frontend.atomic import atomic
from krn.frontend.blocks import block_op
from krn.frontend.geometry import Blocks, Geometry, Items, Tiles
from krn.frontend.groups import block, cg, cluster, grid, thread, warp
from krn.frontend.iteration import items
from krn.frontend.kernel import (
    OUT,
    Kernel,
    kernel,
    requires,
    static_assert,
    static_warn,
    target,
)
from krn.frontend.memory import (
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
from krn.frontend.records import AUTO, Auto, Const, struct
from krn.frontend.scopes import (
    Mask,
    shared_array,
    sleep,
)
from krn.frontend.tensor import ein
from krn.frontend.variants import AmbiguousVariant, Family, family
from krn.layout import Aligned, ColMajor, Layout, RowMajor
from krn.lib import lib
from krn.lib.autodiff import Differentiable, differentiable
from krn.math import bitcast
from krn.runtime import host
from krn.runtime.api import device, devices
from krn.runtime.factories import asarray, full_like, ones, ones_like, tensor, zeros_like
from krn.runtime.settings import (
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

__version__ = "0.0.1"

_seal_operations()  # every operation is registered by now, so each refusal's way out is checked before a call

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
    "Numerics",
    "PerformanceWarning",
    "PingPong",
    "Portable",
    "Precision",
    "PrecisionWarning",
    "QMatrix",
    "QTile",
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
    "lib",
    "linalg",
    "log",
    "ones",
    "ones_like",
    "pipelined",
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
