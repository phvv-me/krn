"""Torch tensors of the benchmark's number types: the plumbing every version on torch tensors shares (torch,
torch.compile, Triton, Helion and the rest), so a version file holds only its algorithm and its tokens count the
algorithm, as krn's own `tensor()` already allows. Only those versions import this module; kbench needs no torch.

A float32 array moves as it is; bfloat16 and float8_e4m3fn move by bit pattern into tensors of their own dtype;
float4_e2m1fn, which torch holds no dtype of, moves as one uint8 code an element."""

import ml_dtypes
import numpy as np
import pytest
import torch

FP4_VALUES = np.arange(16, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn).astype(np.float32)
_MIDS = (FP4_VALUES[1:8] + FP4_VALUES[:7]) / 2
FP4_BOUNDS = np.where(np.arange(7) % 2, np.nextafter(_MIDS, np.float32(-np.inf)), _MIDS).astype(np.float32)
FP8_OVERFLOW = 464.0
_HELD = {"bfloat16": (np.int16, torch.bfloat16), "float8_e4m3fn": (np.uint8, torch.float8_e4m3fn)}
_NUMPY = {torch.bfloat16: ml_dtypes.bfloat16, torch.float8_e4m3fn: ml_dtypes.float8_e4m3fn}

if hasattr(torch.backends.cudnn, "conv"):
    torch.backends.cudnn.conv.fp32_precision = "ieee"
else:
    torch.backends.cudnn.allow_tf32 = False


def best_device() -> str | None:
    """The device torch runs on here: the Apple GPU, else a CUDA device, else None."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


def torch_device(kind: str, vendor: str, ordinal: int) -> str:
    """Torch's name of the device a version was given, or a skip where this torch has none."""
    if kind != "gpu":
        return "cpu"
    cuda = "nv" if torch.version.hip is None else "amd"
    cards = {cuda: (f"cuda:{ordinal}", torch.cuda), "apple": ("mps", torch.mps), "intel": (f"xpu:{ordinal}", torch.xpu)}
    name, backend = cards.get(vendor, ("", None))
    if backend is None or not backend.is_available():
        pytest.skip(f"unsupported: this torch has no device for a GPU of {vendor}")
    return name


def hold(a: np.ndarray, device: str) -> torch.Tensor:
    """The array `a`, of any shape, on `device` as a tensor of its shape and number type.

    float4_e2m1fn becomes uint8 codes."""
    if a.dtype.name == "float4_e2m1fn":
        return torch.from_numpy(a.view(np.uint8)).to(device)
    if (held := _HELD.get(a.dtype.name)) is None:
        return torch.as_tensor(a, device=device)
    bits, dtype = held
    return torch.from_numpy(a.view(bits)).view(dtype).to(device)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    """The tensor `t`, of any shape, on the host as an array of its shape and number type.

    uint8 is read as float4_e2m1fn codes."""
    if t.dtype == torch.uint8:
        return t.cpu().numpy().view(ml_dtypes.float4_e2m1fn)
    if t.dtype not in _NUMPY:
        return t.cpu().numpy()
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.uint8).cpu().numpy().view(_NUMPY[t.dtype])


class Codec:
    """The float32 values of held tensors on one device, and the held form of float32 values: what a version that
    computes in float32 decodes its inputs with and encodes its outputs with. Built inside a test, so no device is
    touched while the files are collected."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.lut = torch.tensor(FP4_VALUES, device=device)
        self.bounds = torch.tensor(FP4_BOUNDS, device=device)

    def decode(self, t: torch.Tensor) -> torch.Tensor:
        """The float32 values of `t`, of its shape.

        float8 is widened, float4 codes are looked up, other dtypes stay as they are."""
        if t.dtype == torch.float8_e4m3fn:
            return t.float()
        if t.dtype == torch.uint8:
            return self.lut[t.long()]
        return t

    def encode(self, values: torch.Tensor, held: torch.dtype) -> torch.Tensor:
        """`values`, of any shape, in the held dtype `held`.

        float4 is its nearest code, ties going to the even one."""
        if held == torch.uint8:
            return torch.bucketize(values.abs(), self.bounds).to(torch.uint8) | ((values < 0).to(torch.uint8) << 3)
        if held == torch.float8_e4m3fn:
            values = torch.where(values.abs() >= FP8_OVERFLOW, torch.nan, values)
        return values.to(held)

    def hold(self, a: np.ndarray) -> torch.Tensor:
        """The array `a`, of any shape, on this codec's device in its number type (`hold`)."""
        return hold(a, self.device)
