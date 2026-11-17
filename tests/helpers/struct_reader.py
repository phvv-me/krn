"""A second module that imports the struct of struct_bodies and defines its own `scaled`, which adds instead of
multiplying, so each module's helper must be the one its own kernels call."""

from krn import T, kernel

from .struct_bodies import Scale


@kernel
def scaled(value: T.f32, factor: T.f32) -> T.f32:
    return value + factor


@kernel
def bias(value: T.f32, factor: T.f32) -> T.f32:
    return scaled(value, factor)


__all__ = ["Scale", "bias", "scaled"]
