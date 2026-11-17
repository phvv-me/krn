"""The schedule vocabulary: the launch choices a tuner may vary, typed and bounded by the target.

A `Space` names the axes of one kernel and the width of its elements. Its choices are tile sizes, vector width, loop
order, block threads, unrolling and pipeline depth. Program logic and runtime arguments have no field here, so no search
over a space can change what a kernel computes. `Space.candidates(target)` yields only the schedules the target admits,
and `Space.admit` raises the explained `TargetError` for one it does not. `Candidate.check` refuses a proposal that
names a semantic setting, and `Pinned` freezes a schedule and its artifact for a non-routine reduction order until
retuning.
"""

import hashlib
import itertools
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import fields, replace
from math import prod
from typing import Self

from krn._internals.dataclass import value
from krn._internals.layers import Identity
from krn.facts.targets import Feature, Lanes, Target
from krn.frontend.geometry import Blocks, Tiles

from ..errors import CaptureError, TargetError
from .contract import NumericContract, ReductionOrder
from .heuristics import MAX_THREADS

MAX_AXES = 3  # one axis per grid dimension, x, y and z
TILES = (8, 16, 32, 64, 128, 256)
THREADS = (32, 64, 128, 256, 512, MAX_THREADS)
VECTORS = (1, 2, 4, 8, 16)
UNROLLS = (1, 2, 4, 8)
STAGES = (1, 2, 3, 4)
LOAD_BYTES = 16  # one 128-bit transaction per thread on a GPU
SEMANTICS = {
    "dtype": "the dtype of the operands and the result",
    "accumulator": "the dtype that sums and products accumulate in",
    "rounding": "how each operation rounds its result",
    "contraction": "whether a multiply and an add fuse into one rounding",
    "exceptions": "which overflow, invalid and divide-by-zero conditions are checked and raised",
    "alias": "whether an output may share memory with an input",
    "reproducibility": "the bits the launch promises to repeat",
    "invariance": "the bits that stay equal across batch, layout, tiling or partition",
}


@value
class Domain:
    """The values a setting admits on one target, and the hardware reason the other values are refused."""

    values: tuple[int, ...]
    why: str


@value
class Candidate:
    """One schedule of a `Space`: the tile per axis, the loop order, the vector width, the block threads, the unrolling
    and the pipeline depth. Every field is a schedule choice."""

    tile: tuple[int, ...]
    order: tuple[str, ...]
    vector: int
    threads: int
    unroll: int
    stages: int

    def launch(self, shape: Sequence[int]) -> Blocks:
        """The grid that covers `shape` with these tiles, and the threads of each block."""
        return replace(Tiles(tuple(shape), self.tile).blocks, threads=self.threads)

    @classmethod
    def check(cls, names: Iterable[str]) -> None:
        """Refuse a proposal that names a semantic setting or anything outside the schedule vocabulary."""
        allowed = [field.name for field in fields(cls)]
        for name in names:
            if name in SEMANTICS:
                raise CaptureError(
                    None,
                    f"{name} is not a schedule choice: it changes {SEMANTICS[name]}, which no schedule may change; "
                    f"a schedule chooses only {', '.join(allowed)}",
                )
            if name not in allowed:
                raise CaptureError(
                    None, f"{name} is not a schedule choice; a schedule chooses only {', '.join(allowed)}"
                )


class Adapter(ABC):
    """The choices one compiler adapter admits for a schedule. Each vendor states its own thread and vector rules, so
    the common `Space` never assumes one vendor's widths or limits."""

    @abstractmethod
    def threads(self, target: Target) -> Domain: ...

    @abstractmethod
    def vectors(self, element_bytes: int, target: Target) -> Domain: ...


@value
class Groups(Adapter):
    """A block of whole groups of the target's lanes (warps, wavefronts or SIMD-groups), at most `ceiling` threads, with
    one 128-bit load per thread."""

    group: str
    ceiling: int = MAX_THREADS

    def threads(self, target: Target) -> Domain:
        return Domain(
            values=tuple(width for width in THREADS if width % target.warp_size == 0 and width <= self.ceiling),
            why=f"a block is whole {self.group} of {target.warp_size} lanes, at most {self.ceiling} threads",
        )

    def vectors(self, element_bytes: int, target: Target) -> Domain:
        return _widths(element_bytes, LOAD_BYTES, target)


class Subgroups(Adapter):
    """Intel sub-groups of 8, 16 or 32 lanes, chosen per kernel, so a block is a multiple of 32 that each of them
    divides, at most the Xe-LP work-group limit of 512 threads (Intel's GPU optimization guide, the Xe-LP column).
    No vector width is admitted until a device cell measures a wider load."""

    CEILING = 512

    def threads(self, target: Target) -> Domain:
        return Domain(
            values=tuple(width for width in THREADS if width % 32 == 0 and width <= self.CEILING),
            why=f"a block is whole sub-groups of 8, 16 or 32 lanes, which 32 divides, at most {self.CEILING} threads "
            f"on {target.arch}",
        )

    def vectors(self, element_bytes: int, target: Target) -> Domain:
        return Domain(
            values=(1,),
            why=f"a vector load on {target.arch} is unmeasured, so only scalar access is admitted until a device cell "
            "measures a wider one",
        )


class Single(Adapter):
    """The CPU: a tile is one thread, and a vector is at most the float32 lanes of a register."""

    def threads(self, target: Target) -> Domain:
        return Domain(values=(1,), why="the CPU runs a tile as one thread by default")

    def vectors(self, element_bytes: int, target: Target) -> Domain:
        return _widths(element_bytes, 4 * target.warp_size, target)


def _adapter(target: Target) -> Adapter:
    """The lane rules of `target`, read from how its threads run together."""
    match target.lanes:
        case Lanes.GROUPS:
            return Groups(group=target.group_name)
        case Lanes.SUBGROUPS:
            return Subgroups()
        case Lanes.SINGLE:
            return Single()


def _widths(element_bytes: int, limit: int, target: Target) -> Domain:
    return Domain(
        values=tuple(width for width in VECTORS if width * element_bytes <= limit),
        why=f"a vector of {element_bytes}-byte elements is at most {limit} bytes on {target.arch}",
    )


@value
class Space:
    """The schedule choices of one kernel: its axes from the outermost to the innermost memory dimension, and the bytes
    of one element. The innermost axis is the one a vector runs along."""

    axes: tuple[str, ...]
    element_bytes: int
    tiles: tuple[int, ...] = TILES

    def __post_init__(self) -> None:
        if not 1 <= len(self.axes) <= MAX_AXES or len(set(self.axes)) != len(self.axes):
            raise ValueError(f"axes={self.axes}: expected 1 to {MAX_AXES} distinct names, one per grid dimension")
        if self.element_bytes < 1 or not self.tiles or min(self.tiles) < 1:
            raise ValueError(f"element_bytes={self.element_bytes} tiles={self.tiles}: expected positive sizes")

    def thread_domain(self, target: Target) -> Domain:
        return _adapter(target).threads(target)

    def vector_domain(self, target: Target) -> Domain:
        return _adapter(target).vectors(self.element_bytes, target)

    def stage_domain(self, target: Target) -> Domain:
        if target.has(Feature.ASYNC_COPY):
            return Domain(values=STAGES, why=f"the space pipelines at most {STAGES[-1]} stages")
        return Domain(values=(1,), why=f"pipeline stages need asynchronous copies, which {target.arch} lacks")

    def admit(self, candidate: Candidate, target: Target) -> None:
        """Raise the explained `TargetError` for the first setting `target` cannot take; return when it takes all."""
        if len(candidate.tile) != len(self.axes) or sorted(candidate.order) != sorted(self.axes):
            raise ValueError(
                f"tile={candidate.tile} order={candidate.order}: expected one tile per axis {self.axes} and a loop "
                "order that permutes them"
            )
        for size in candidate.tile:
            _within(f"tile={size}", size, Domain(values=self.tiles, why="the space tiles only these sizes"), target)
        _within(f"threads={candidate.threads}", candidate.threads, self.thread_domain(target), target)
        _within(f"vector={candidate.vector}", candidate.vector, self.vector_domain(target), target)
        _within(f"stages={candidate.stages}", candidate.stages, self.stage_domain(target), target)
        unrolls = Domain(values=UNROLLS, why="the space unrolls at most this many times")
        _within(f"unroll={candidate.unroll}", candidate.unroll, unrolls, target)
        if candidate.tile[-1] % candidate.vector:
            raise TargetError(
                f"vector={candidate.vector}",
                target.arch,
                f"it runs along the innermost tile of {candidate.tile[-1]} elements, which it does not divide",
                "choose a vector that divides the innermost tile, or a larger innermost tile",
            )
        staged = prod(candidate.tile) * self.element_bytes * candidate.stages
        if staged > target.shared_bytes:
            raise TargetError(
                f"tile={candidate.tile} with stages={candidate.stages}",
                target.arch,
                f"it stages {staged} bytes of shared memory, and the target has {target.shared_bytes}",
                "use a smaller tile or fewer stages",
            )

    def candidates(self, target: Target) -> Iterator[Candidate]:
        """Every schedule `target` admits, in a fixed order, generated lazily so the caller bounds the count."""
        for tile, order, vector, threads, stages in itertools.product(
            itertools.product(self.tiles, repeat=len(self.axes)),
            itertools.permutations(self.axes),
            self.vector_domain(target).values,
            self.thread_domain(target).values,
            self.stage_domain(target).values,
        ):
            for unroll in UNROLLS:
                candidate = Candidate(
                    tile=tile, order=order, vector=vector, threads=threads, unroll=unroll, stages=stages
                )
                try:
                    self.admit(candidate, target)
                except TargetError:
                    continue
                yield candidate


@value
class Pinned:
    """The schedule and artifact a non-routine reduction order froze. The block's lanes fix the pinned reduction tree of
    every float sum, and the artifact names the compiler and the source it wrote, so a launch that differs in either
    computes other bits. Retuning records a new pin with `Pinned.of`; a launch never replaces one silently."""

    candidate: Candidate
    artifact: str

    @classmethod
    def of(cls, candidate: Candidate, source: str, compiler: Identity) -> Self:
        return cls(candidate=candidate, artifact=_artifact(source, compiler))

    def admit(self, launch: Self, contract: NumericContract) -> None:
        """Return when the contract freezes no order or `launch` reproduces this pin; otherwise raise naming each part
        that differs."""
        if contract.reduction_order is ReductionOrder.ROUTINE or launch == self:
            return
        differs = [
            name
            for name, same in (
                ("schedule", launch.candidate == self.candidate),
                ("artifact", launch.artifact == self.artifact),
            )
            if not same
        ]
        raise CaptureError(
            None,
            f"the launch does not match the pin in {' and '.join(differs)}, which fixes the reduction tree under "
            f"reduction_order={contract.reduction_order}; retune explicitly with Pinned.of to record a new pin",
        )


def _artifact(source: str, compiler: Identity) -> str:
    """The digest of the compiler identity and the source it wrote; a change to either changes the bits a pin means."""
    return hashlib.sha256(f"{compiler!r}\n{source}".encode()).hexdigest()


def _within(setting: str, value: int, domain: Domain, target: Target) -> None:
    if value not in domain.values:
        raise TargetError(
            setting,
            target.arch,
            domain.why,
            f"use one of {', '.join(map(str, domain.values))}",
        )
