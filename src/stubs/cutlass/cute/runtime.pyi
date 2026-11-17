"""The DLPack entry point of `cutlass.cute.runtime`, for the checkers: the CuTe backend passes krn's
device tensors to it."""

from cutlass.cute import Tensor

from krn.runtime.cuda_launch import LaunchTensor

def from_dlpack(tensor: LaunchTensor) -> Tensor: ...
