"""Where a call ran: `RanOn`, the call a probe reads, and the probes that read it. A probe reads the framework that the
version imported, after the call, never the file name, and answers UNKNOWN where its framework does not say, so that no
guess reaches a row."""

import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum, auto
from types import ModuleType
from typing import ClassVar

import numpy as np

from ._values import value

UNKNOWN = "unknown"


class RanOn(StrEnum):
    """The kind of device that executed a call's work, or UNKNOWN where no probe can tell."""

    CPU = auto()
    GPU = auto()
    UNKNOWN = auto()

    @classmethod
    def of_kind(cls, kind: str) -> RanOn:
        """The placement of a device of `kind`: `gpu` or `cpu`, and UNKNOWN for a kind kbench does not place."""
        return cls(kind) if kind in (cls.CPU, cls.GPU) else cls.UNKNOWN


@value
class Placement:
    """Where a call ran: the kind of device, its name and its vendor, each `unknown` where nothing reports it."""

    device: str
    ran_on: RanOn
    vendor: str = UNKNOWN


UNPLACED = Placement(device=UNKNOWN, ran_on=RanOn.UNKNOWN)


@value
class Call[**P, R]:
    """One call of a version: its callable and what it returned, which a probe reads after the call ran."""

    fn: Callable[P, R]
    output: R


class Probe(ABC):
    """Reads where a call ran. It answers UNKNOWN where its framework does not say."""

    @abstractmethod
    def ran_on[**P, R](self, call: Call[P, R]) -> RanOn:
        """Where the work of `call` ran."""

    def vendor[**P, R](self, call: Call[P, R]) -> str:
        """The vendor of the GPU that ran `call`, UNKNOWN where the framework does not say."""
        return UNKNOWN


class OutputProbe(Probe):
    """Reads where a call ran from what it returned. A call that returns several outputs (a tuple or a list) ran where
    all of them say."""

    def ran_on[**P, R](self, call: Call[P, R]) -> RanOn:
        parts = call.output if isinstance(call.output, tuple | list) else (call.output,)
        places = {self.read_output(part) for part in parts}
        return places.pop() if len(places) == 1 else RanOn.UNKNOWN

    @abstractmethod
    def read_output[R](self, output: R) -> RanOn:
        """Where one output of a call says its work ran."""


class NoProbe(Probe):
    """A language no framework reads here, so its placement stays unknown until a driver reports one."""

    def ran_on[**P, R](self, call: Call[P, R]) -> RanOn:
        return RanOn.UNKNOWN


class FrameworkProbe(OutputProbe):
    """A probe that reads the framework its version imported. The framework is in `sys.modules` once the call ran, so
    the probe never imports a framework that kbench does not otherwise need."""

    module: ClassVar[str]

    def read_output[R](self, output: R) -> RanOn:
        if (framework := sys.modules.get(self.module)) is None:
            return RanOn.UNKNOWN
        return self.read(framework, output)

    @abstractmethod
    def read[R](self, framework: ModuleType, output: R) -> RanOn:
        """Where the framework says the call ran, given the output it returned."""


_TORCH_DEVICES = {"cuda": RanOn.GPU, "mps": RanOn.GPU, "xpu": RanOn.GPU, "cpu": RanOn.CPU}
_JAX_GPU_PLATFORMS = frozenset({"cuda", "gpu", "metal", "rocm"})


class TorchProbe(FrameworkProbe):
    """The device type of a torch tensor: cuda, mps and xpu are GPUs, cpu is the CPU."""

    module = "torch"

    def read[R](self, framework: ModuleType, output: R) -> RanOn:
        if not isinstance(output, framework.Tensor):
            return RanOn.UNKNOWN
        return _TORCH_DEVICES.get(output.device.type, RanOn.UNKNOWN)

    def vendor[**P, R](self, call: Call[P, R]) -> str:
        """The vendor of the GPU a tensor lives on: `cuda` is AMD's in a ROCm build and NVIDIA's in any other."""
        output = call.output[0] if isinstance(call.output, tuple | list) else call.output
        if (framework := sys.modules.get(self.module)) is None or not isinstance(output, framework.Tensor):
            return UNKNOWN
        cuda = "nv" if framework.version.hip is None else "amd"
        return {"cuda": cuda, "mps": "apple", "xpu": "intel"}.get(output.device.type, UNKNOWN)


class JaxProbe(FrameworkProbe):
    """The platform of the devices a JAX array lives on: gpu, cuda, rocm and metal are GPUs, cpu is the CPU."""

    module = "jax"

    def read[R](self, framework: ModuleType, output: R) -> RanOn:
        if not isinstance(output, framework.Array):
            return RanOn.UNKNOWN
        platforms = {device.platform for device in output.devices()}
        if platforms == {"cpu"}:
            return RanOn.CPU
        return RanOn.GPU if platforms and platforms <= _JAX_GPU_PLATFORMS else RanOn.UNKNOWN


class MlxProbe(FrameworkProbe):
    """The device MLX computes on by default, which is where its arrays are made."""

    module = "mlx.core"

    def read[R](self, framework: ModuleType, output: R) -> RanOn:
        return RanOn.GPU if framework.default_device().type == framework.gpu else RanOn.CPU


class TaichiProbe(FrameworkProbe):
    """The arch Taichi initialized: cpu is the CPU, and each accelerator backend is a GPU."""

    module = "taichi"

    def read[R](self, framework: ModuleType, output: R) -> RanOn:
        arch = framework.cfg.arch
        if arch == framework.cpu:
            return RanOn.CPU
        accelerators = (framework.cuda, framework.metal, framework.vulkan, framework.opengl, framework.amdgpu)
        return RanOn.GPU if arch in accelerators else RanOn.UNKNOWN


class WarpProbe(FrameworkProbe):
    """The device of the Warp array a launch wrote: a CUDA device is a GPU, the CPU device is the CPU."""

    module = "warp"

    def read[R](self, framework: ModuleType, output: R) -> RanOn:
        if not isinstance(output, framework.array):
            return RanOn.UNKNOWN
        if output.device.is_cuda:
            return RanOn.GPU
        return RanOn.CPU if output.device.is_cpu else RanOn.UNKNOWN


class CudaArrayProbe(OutputProbe):
    """An array in NVIDIA card memory, as Numba-CUDA-MLIR and CuPy return it: it exposes `__cuda_array_interface__`."""

    def read_output[R](self, output: R) -> RanOn:
        return RanOn.GPU if hasattr(output, "__cuda_array_interface__") else RanOn.UNKNOWN


class NumpyProbe(OutputProbe):
    """A NumPy array or scalar is host memory, so the call that returned one ran on the CPU."""

    def read_output[R](self, output: R) -> RanOn:
        return RanOn.CPU if isinstance(output, np.ndarray | np.generic) else RanOn.UNKNOWN


CUDA_ARRAY = CudaArrayProbe()
JAX = JaxProbe()
MLX = MlxProbe()
NO_PROBE = NoProbe()
NUMPY = NumpyProbe()
TAICHI = TaichiProbe()
TORCH = TorchProbe()
WARP = WarpProbe()
