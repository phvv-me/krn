import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, TypeIs

import numpy as np

from . import tracing
from ._internals.annotations import signature
from ._internals.dataclass import value
from .frontend.tensor import Tensor
from .trees import Pins, Tree, pinned, pinning

if TYPE_CHECKING:
    from .frontend.kernel import Keyword, Placed
    from .runtime.api import HostArgument, Returned
    from .runtime.api import Launch as Geometry

RETURNED = "return"
VERSION = 1


class ReplayMismatch(RuntimeError):
    """A replayed launch is not the one its receipt records, or it wrote other bits."""


@value
class Launch:
    """What decided the bits of one launch: the kernel's name and source digest, the target it ran on, the digest of
    its specialization key, its launch geometry, the tree of each reduction the compiler built (the reduction, where
    it is written, its tree), and the digest of each argument before the launch and of each array it wrote. It holds
    no values."""

    kernel: str
    source: str
    target: str
    key: str
    geometry: str
    trees: tuple[tuple[str, str, str], ...]
    inputs: tuple[tuple[str, str], ...]
    outputs: tuple[tuple[str, str], ...]
    schedule_id: str | None = None
    invocation_id: int | None = None

    def tree(self, reduction: str) -> Tree:
        """The tree of the reduction named `reduction`, as `explain()` names it."""
        for what, _, tree in self.trees:
            if what == reduction:
                return Tree.parse(tree)
        raise KeyError(
            f"{self.kernel} records no reduction `{reduction}`: it has {[what for what, _, _ in self.trees]}"
        )


class Receipt:
    """The launches of a `record` block, in order: what a later `replay` needs to reproduce their bits, and no data."""

    def __init__(self, launches: Sequence[Launch] = ()) -> None:
        self.launches = list(launches)

    def save(self, path: str | Path) -> None:
        document = {"version": VERSION, "launches": [asdict(launch) for launch in self.launches]}
        Path(path).write_text(json.dumps(document, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Receipt:
        document = json.loads(Path(path).read_text())
        if document.get("version") != VERSION:
            raise ValueError(f"{path} is a receipt of version {document.get('version')}, and this krn reads {VERSION}")
        return cls(
            [
                Launch(
                    kernel=str(launch["kernel"]),
                    schedule_id=launch.get("schedule_id"),
                    invocation_id=launch.get("invocation_id"),
                    source=str(launch["source"]),
                    target=str(launch["target"]),
                    key=str(launch["key"]),
                    geometry=str(launch["geometry"]),
                    trees=tuple((str(what), str(where), str(tree)) for what, where, tree in launch["trees"]),
                    inputs=tuple((str(name), str(digest)) for name, digest in launch["inputs"]),
                    outputs=tuple((str(name), str(digest)) for name, digest in launch["outputs"]),
                )
                for launch in document["launches"]
            ]
        )


class Session(ABC):
    """What a `record` or a `replay` block does with each launch inside it."""

    def __init__(self) -> None:
        self.seen: list[Launch] = []

    @abstractmethod
    def after(self, found: Launch) -> None:
        """What the session does with a launch that ran."""

    def pins(self, kernel: str, target: str, trees: tuple[tuple[str, str, str], ...]) -> Pins:
        """The trees a launch of `kernel` on `target` must fold its reductions in, none unless a replay says so; `trees`
        are the ones the target folds them in by itself."""
        return ()

    def launched(
        self, placed: Placed, args: tuple[HostArgument, ...], launch: Geometry | None, kwargs: Mapping[str, Keyword]
    ) -> Returned:
        """Run one launch, reading what decided its bits before it and what it wrote after."""
        explained = placed.explain(*args, launch=launch, **kwargs)
        if pins := self.pins(placed.kernel.name, explained.target, explained.trees):
            with pinning(pins):
                return self.launched(placed, args, launch, kwargs)
        names = signature(placed.kernel.fn).parameters
        held = dict(zip(names, args, strict=False)) | dict(kwargs)
        read, written = ({path.split(".")[0] for path in paths} for paths in (explained.reads, explained.writes))
        before = {name: _digest(held[name]) for name in held if name in read or not _is_array(held[name])}
        token = _session.set(None)
        try:
            returned = placed(*args, launch=launch, **kwargs)
        finally:
            _session.reset(token)
        wrote = {name: _digest(held[name]) for name in held if name in written}
        results = returned if isinstance(returned, tuple) else () if returned is None else (returned,)
        wrote |= {f"{RETURNED}{index}": _digest(result) for index, result in enumerate(results)}
        invocation = tracing.current_invocation()
        found = Launch(
            kernel=placed.kernel.name,
            schedule_id=invocation.schedule_id if invocation else None,
            invocation_id=invocation.id if invocation else None,
            source=sha256(inspect.getsource(placed.kernel.fn).encode()).hexdigest(),
            target=explained.target,
            key=explained.cache,
            geometry=str(explained.geometry.get("launch", "")),
            trees=explained.trees,
            inputs=tuple(before.items()),
            outputs=tuple(wrote.items()),
        )
        self.seen.append(found)
        self.after(found)
        return returned


class Recording(Session):
    def __init__(self, receipt: Receipt) -> None:
        super().__init__()
        self.receipt = receipt

    def after(self, found: Launch) -> None:
        self.receipt.launches.append(found)


class Replaying(Session):
    """The launches of a `replay` block against a receipt. A block may cover the whole receipt or any part of it (one
    layer, one launch): each launch takes the first recorded launch of its kernel that it has not replayed yet and
    that read the same bits, and `missing` lists what the block did not cover."""

    IDENTITY = ("source", "trees")
    PLACE = ("target", "key", "geometry")

    def __init__(self, receipt: Receipt) -> None:
        super().__init__()
        self.receipt = receipt
        self.matched: list[int] = []

    @property
    def missing(self) -> list[Launch]:
        """The recorded launches that no launch of the block replayed."""
        return [launch for index, launch in enumerate(self.receipt.launches) if index not in self.matched]

    def after(self, found: Launch) -> None:
        where = f"launch {len(self.seen) - 1} ({found.kernel} on {found.target})"
        open_ = [
            (index, recorded)
            for index, recorded in enumerate(self.receipt.launches)
            if index not in self.matched and recorded.kernel == found.kernel
        ]
        if not open_:
            raise ReplayMismatch(f"{where} is not in the receipt, or each recorded launch of it was replayed already")
        same = [index for index, recorded in open_ if not self._difference(found, recorded)]
        if not same:
            raise ReplayMismatch(f"{where} {self._difference(found, open_[0][1])}")
        self.matched.append(same[0])
        recorded = self.receipt.launches[same[0]]
        if recorded.outputs != found.outputs:
            names = sorted({name for name, _ in set(found.outputs) ^ set(recorded.outputs)})
            raise ReplayMismatch(f"{where} wrote other bits than the receipt records in {', '.join(names)}")

    def _difference(self, found: Launch, recorded: Launch) -> str:
        """How a launch differs from a recorded launch of its kernel, empty when it is that launch again. A launch
        on another target than the recorded one, or one that folds in pinned trees, is compared by its source, trees
        and inputs: its specialization is not the recorded one. An argument that the launch also writes may have held
        other bits before it, as scratch memory does, when everything it wrote is as recorded."""
        moved = recorded.target != found.target or bool(pinned())
        names = self.IDENTITY if moved else (*self.IDENTITY, *self.PLACE)
        for name in names:
            if (now := getattr(found, name)) != (then := getattr(recorded, name)):
                return f"differs from the receipt in its {name}: recorded {then!r}, now {now!r}"
        changed = {name for name, _ in set(found.inputs) ^ set(recorded.inputs)}
        if found.outputs == recorded.outputs:
            changed -= {name for name, _ in found.outputs}
        if changed:
            return f"read other bits than the receipt records in {', '.join(sorted(changed))}"
        return ""

    def pins(self, kernel: str, target: str, trees: tuple[tuple[str, str, str], ...]) -> Pins:
        """The trees of the next recorded launch of `kernel`, when no pin is set yet and this launch would fold in
        other trees: it ran on another target, or the compiler has changed the order this target folds in since the
        receipt was kept."""
        if pinned():
            return ()
        for index, recorded in enumerate(self.receipt.launches):
            if index not in self.matched and recorded.kernel == kernel:
                if recorded.target == target and recorded.trees == trees:
                    return ()
                return tuple((what, where, Tree.parse(tree)) for what, where, tree in recorded.trees)
        return ()


_session: ContextVar[Session | None] = ContextVar("krn_receipt_session", default=None)


def session() -> Session | None:
    """The `record` or `replay` block this launch is inside, if any."""
    return _session.get()


@contextmanager
def record() -> Generator[Receipt]:
    """`with krn.record() as receipt:` records what decided the bits of each launch in the block. Kernels run as they
    always do; the receipt holds trees and digests, no values, and `receipt.save(path)` keeps it."""
    receipt = Receipt()
    token = _session.set(Recording(receipt))
    try:
        yield receipt
    finally:
        _session.reset(token)


@contextmanager
def replay(receipt: Receipt) -> Generator[Replaying]:
    """`with krn.replay(receipt) as replayed:` runs the block's launches against the receipt, the whole of it or any
    part: each must be a recorded kernel with its recorded specialization and trees, read the recorded inputs and
    write the recorded bits, else `ReplayMismatch` names the first launch that differs and how. `replayed.missing`
    lists the recorded launches the block did not make."""
    replaying = Replaying(receipt)
    token = _session.set(replaying)
    try:
        yield replaying
    finally:
        _session.reset(token)


def _digest(argument: HostArgument | Keyword) -> str:
    """The digest of an array's dtype, shape and bytes, read from the device if it lives there; a number as it is
    written; anything else by the name of what it is."""
    if isinstance(argument, bool | int | float | str):
        return repr(argument)
    if _is_array(argument):
        values = argument if isinstance(argument, np.ndarray) else argument.numpy()
        header = f"{values.dtype}{values.shape}".encode()
        return sha256(header + np.ascontiguousarray(values).tobytes()).hexdigest()
    return getattr(argument, "name", None) or type(argument).__name__


def _is_array(argument: HostArgument | Keyword) -> TypeIs[np.ndarray | Tensor]:
    return isinstance(argument, np.ndarray | Tensor)
