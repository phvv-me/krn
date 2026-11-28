from krn import T, kernel

from .struct_bodies import Scale


@kernel
def scaled(value: T.f32, factor: T.f32) -> T.f32:
    return value + factor


@kernel
def bias(value: T.f32, factor: T.f32) -> T.f32:
    return scaled(value, factor)


__all__ = ["Scale", "bias", "scaled"]
