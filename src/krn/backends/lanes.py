"""Admission of a block size by the lane trees of a kernel, shared by the backends that tree over lanes, and the launch
values that every backend passes. Only the reductions `on_tree` names are lane trees: a sequential fold admits any
block."""

from dataclasses import fields, is_dataclass
from fractions import Fraction

import numpy as np

from krn._internals.nvvm.reduce_tree import on_tree
from krn.compiler.heuristics import WARP, valid_lanes
from krn.compiler.ir import Kernel
from krn.compiler.numerics import expressions
from krn.errors import TargetError
from krn.facts.targets import Target
from krn.runtime.cuda_launch import LaunchTensor, Value
from krn.types.numbers.scalar import Scalar


def value_of[A](argument: A) -> Value:
    """What one argument passes: a number or device tensor as it is, a struct as its fields by name."""
    match argument:
        case np.generic():
            return argument.item()
        case Scalar():
            return argument.value
        case LaunchTensor() | int() | float() | complex() | Fraction():
            return argument
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            return {field.name: value_of(getattr(argument, field.name)) for field in fields(argument)}
    raise TypeError(f"a launch takes device tensors, numbers and structs, not {type(argument).__name__}")


def admit_lanes(kernel: Kernel, threads: int, target: Target) -> None:
    """Refuse a block of `threads` that a lane-tree reduction of `kernel` cannot take, before anything compiles. Every
    reproducibility level refuses it: a lane-tree reduction always sums over lanes, and no lane tree takes the count."""
    if valid_lanes(threads) or not any(on_tree(found) for found in expressions(kernel)):
        return
    raise TargetError(
        f"a block of {threads} threads under a lane-tree reduction of `{kernel.name}`",
        target.arch,
        f"a lane tree needs 1, 2, 4, 8 or 16 threads, or a multiple of {WARP}, and {threads} is neither",
        f"launch with a power-of-two block or a multiple of {WARP} threads",
    )
