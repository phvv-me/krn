from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from hashlib import blake2b
from math import prod
from operator import index
from sys import maxsize
from typing import SupportsIndex

from numpy import floating

from .frontend import rng
from .frontend.iteration import items
from .frontend.kernel import Kernel, kernel
from .frontend.memory import DeviceArg, Shape, Tensor, Vector, empty, shape_dims
from .types import Scalar, f32, u1, u64


@dataclass(frozen=True)
class PhiloxKey:
    """A Philox key and its upper 64 counter bits. Reusing both replays the same indexed samples."""

    seed: int
    stream: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        seed, stream = index(self.seed), index(self.stream)
        if not 0 <= seed < 1 << 64:
            raise ValueError("PhiloxKey requires an unsigned 64-bit seed")
        if not 0 <= stream < 1 << 64:
            raise ValueError("PhiloxKey requires an unsigned 64-bit stream")
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "stream", stream)

    def _derive(self, domain: bytes, label: int) -> PhiloxKey:
        words = (self.seed, self.stream, label)
        payload = b"".join(word.to_bytes(8, "little") for word in words)
        digest = blake2b(payload, digest_size=16, person=domain).digest()
        return PhiloxKey(seed=int.from_bytes(digest[:8], "little"), stream=int.from_bytes(digest[8:], "little"))

    def fold_in(self, label: SupportsIndex) -> PhiloxKey:
        """Derive a replayable key for an unsigned 64-bit label, such as a batch or replica ID."""
        label = index(label)
        if not 0 <= label < 1 << 64:
            raise ValueError("fold_in requires an unsigned 64-bit label")
        return self._derive(b"krn.philox.fold", label)

    def split(self, count: SupportsIndex = 2) -> tuple[PhiloxKey, ...]:
        """Derive children in index order. Asking for more children preserves the existing prefix."""
        count = index(count)
        if not 0 <= count <= maxsize:
            raise ValueError(f"split count must fit in a tuple of at most {maxsize} children")
        return tuple(self._derive(b"krn.philox.split", i) for i in range(count))


@kernel
def _uniform(out: Vector[f32], start: u64, key: u64, stream: u64) -> None:
    for i in items(out):
        out[i] = rng.uniform_at(start + u64(i), key, stream)


@kernel
def _bernoulli(out: Vector[u1], start: u64, key: u64, stream: u64, threshold: u64) -> None:
    for i in items(out):
        out[i] = rng.bernoulli_at(start + u64(i), key, threshold, stream)


@kernel
def _normal(out: Vector[f32], start: u64, key: u64, stream: u64) -> None:
    for i in items(out):
        out[i] = rng.normal_at(start + u64(i), key, stream)


type _Key = PhiloxKey | SupportsIndex
type _Probability = float | floating | Decimal | Fraction


def _probability(p: _Probability) -> Fraction:
    try:
        return Fraction.from_number(p)
    except OverflowError, ValueError:
        raise ValueError("probability must be finite") from None


def bernoulli_threshold(p: _Probability) -> int:
    """The full-word Bernoulli threshold for p, rounded to nearest with ties to even."""
    probability = _probability(p)
    if not 0 <= probability <= 1:
        raise ValueError("Bernoulli probability must be in [0, 1]")
    return round(probability * (1 << 32))


def keep_threshold(p: _Probability) -> int:
    """The nearest representable u32 keep threshold for a drop probability strictly between zero and one."""
    drop = _probability(p)
    if not 0 < drop < 1:
        raise ValueError("drop probability must be strictly between zero and one")
    return min(2**32 - 1, bernoulli_threshold(1 - drop))


def _samples[S: Scalar](
    key: _Key, shape: Shape, offset: int, device: DeviceArg, dtype: type[S], draw: Kernel[..., None], *args: int
) -> Tensor[S]:
    key = key if isinstance(key, PhiloxKey) else PhiloxKey(index(key))
    dims = shape_dims(shape)
    count = prod(dims)
    start = index(offset)
    if start < 0 or start + count > 1 << 64:
        raise ValueError("requested sample indices must fit in an unsigned 64-bit word")
    out = empty(dims, dtype=dtype, device=device)
    if count:
        draw(out.reshape(count), start, key.seed, key.stream, *args)
    return out


def uniform(key: _Key, shape: Shape, *, offset: int = 0, device: DeviceArg = None) -> Tensor[f32]:
    """Build an f32 tensor of standard uniform samples. Offsets count elements in row-major order."""
    return _samples(key, shape, offset, device, f32, _uniform)


def bernoulli(
    key: _Key, shape: Shape, *, p: _Probability = 0.5, offset: int = 0, device: DeviceArg = None
) -> Tensor[u1]:
    """Draw booleans with probability p rounded to the nearest multiple of 2**-32 (ties to even)."""
    return _samples(key, shape, offset, device, u1, _bernoulli, bernoulli_threshold(p))


def normal(key: _Key, shape: Shape, *, offset: int = 0, device: DeviceArg = None) -> Tensor[f32]:
    """Build an f32 standard-normal tensor with indexed Box-Muller pairs."""
    return _samples(key, shape, offset, device, f32, _normal)
