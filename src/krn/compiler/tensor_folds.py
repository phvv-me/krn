"""`x.sum()`, `prod()`, `mean()`, `max()` and `min()` of a whole tensor in a kernel."""

import ast
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..facts.targets import REDUCTION_WARP, Feature, Target
from ..frontend import reductions
from ..frontend.memory import Space
from .blocks import is_library
from .checks import limits
from .counting import Counting
from .dtypes import I32, I64, PY_INT, U1, Dtype
from .ir import (
    Assign,
    Binary,
    Const,
    Dim,
    Expr,
    Fn,
    For,
    If,
    Load,
    Math,
    Op,
    SingleBlock,
    Stmt,
    Store,
    Sync,
    TensorRef,
    TensorType,
    Var,
)
from .numerics import portable_refusal

if TYPE_CHECKING:
    from .capture import Builder

COLLECTIVES = {"max": "_max", "mean": "sum", "min": "_min", "prod": "_prod", "sum": "sum"}
DISTANCES = (16, 8, 4, 2, 1)
STAGE_THREADS = 1024
TREES = {"cg.plus": "add", "cg.times": "mul"}
OPERATOR_ROWS = {**TREES, "cg.greater": "maximum", "cg.less": "minimum"}


def canonical_refusal(target: Target, dtype: Dtype, operator: str) -> str | None:
    """Why `target` cannot run the canonical order of `operator` over `dtype` bit for bit."""
    if (row := OPERATOR_ROWS.get(operator)) is None:
        return f"`{operator}` has no measured rounding row on {target.arch}, so its canonical order is not built"
    shuffles = operator in TREES and not target.loop_blocks
    if shuffles and not target.has(Feature.WARP_SHUFFLE):
        return f"the canonical tree folds {REDUCTION_WARP}-lane warps in shuffles, and {target.arch} has none"
    if shuffles and target.warp_size != REDUCTION_WARP:
        return (
            f"the canonical tree folds {REDUCTION_WARP}-lane warps in shuffles, and {target.arch} has "
            f"{target.warp_size}-lane warps: its software tree is not built"
        )
    return portable_refusal(row, dtype, target)


class TensorFold:
    """One such fold, which a single block of threads makes.

    Under canonical numerics it is a fixed tree of 32 lanes over the positions of the tensor, the same on every target
    and at every launch width. Elsewhere each thread folds its share, and a collective of the block joins the shares."""

    def __init__(self, owner: Builder, name: str, ref: TensorRef, node: ast.Call) -> None:
        self.owner, self.name, self.ref, self.node = owner, name, ref, node
        self.ops = Counting(span=owner.module.span(node))
        dtype = ref.type.dtype
        self._refuse(dtype)
        extreme = name in ("max", "min")
        self.acc, self.result = (
            (dtype, dtype) if extreme else reductions.accumulation(dtype, None, None, name, self.ops.span)
        )
        self.canonical = not extreme and self.acc.is_float and owner.canonical_numerics()
        lengths = (Dim(PY_INT, ref, axis, span=self.ops.span) for axis in range(ref.type.rank))
        self.counts = [owner.coerce(length, I64, node) for length in lengths]
        self.size = self.ops.product(self.counts)

    def _coordinate(self, path: str) -> Expr:
        return self.owner.convert(I64, self.owner.intrinsic(path, [], self.node), self.node)

    def _fold(self, rounds: Var, pace: Expr | int, first: Expr, taken: Callable[[Expr], Stmt]) -> None:
        """Take each element of a thread, the one at `first` and each `pace` further, up to `rounds`."""
        ops, turn, index = self.ops, self._local("round", I64), self._local("index", I64)
        loaded = Load(self.ref.type.dtype, self.ref, tuple(ops.parts(index, self.counts)), span=ops.span)
        taking = taken(self.owner.coerce(loaded, self.acc, self.node))
        place = ops.set(index, ops.of(Op.ADD, ops.of(Op.MUL, turn, pace), first))
        inside = If(ops.of(Op.LT, index, self.size), (taking,), (), span=ops.span)
        self.owner.out.append(For(turn, ops.number(0), rounds, 1, (place, inside), span=ops.span))

    def _holds(self, held: Expr) -> Expr:
        return Binary(U1, Op.NE, held, Const(I32, 0, span=self.ops.span), span=self.ops.span)

    def _identity(self) -> Const:
        """What a thread with no element gives, the end of an integer type for an extreme."""
        start: float = int(self.name == "prod")
        if self.name in ("max", "min"):
            ends = (-math.inf, math.inf) if self.acc.is_float else limits(self.acc)
            start = ends[self.name == "min"]
        return Const(self.acc, float(start) if self.acc.is_float else int(start), span=self.ops.span)

    def _joined(self, total: Var, value: Expr) -> Assign:
        """`total` with one more value; an extreme passes a NaN on, as `math.max` and `math.min` do."""
        extreme = {"max": Fn.MAXIMUM, "min": Fn.MINIMUM}.get(self.name)
        if extreme is not None:
            return self.ops.set(total, Math(self.acc, extreme, (total, value), span=self.ops.span))
        combined = Op.MUL if self.name == "prod" else Op.ADD
        return self.ops.set(total, Binary(self.acc, combined, total, value, span=self.ops.span))

    def _local(self, name: str, dtype: Dtype, value: Expr | None = None) -> Var:
        """A new local, which starts at `value`."""
        var = self.owner.declare(self.owner.fresh(name), dtype, self.node)
        if value is not None:
            self.owner.out.append(self.ops.set(var, value))
        return var

    def _native(self) -> Expr:
        """The shares of the threads, each of them every element at the distance of the number of threads."""
        ops = self.ops
        threads = self._local("threads", I64, self._coordinate("grid.num_threads"))
        rank = self._local("rank", I64, self._coordinate("grid.thread_rank"))
        past = ops.of(Op.SUB, ops.of(Op.ADD, self.size, threads), 1)
        rounds = self._local("rounds", I64, ops.of(Op.DIV, past, threads))
        total = self._local("total", self.acc, self._identity())
        self._fold(rounds, threads, rank, lambda loaded: self._joined(total, loaded))
        return self.owner.worked(f"block.{COLLECTIVES[self.name]}(_total)", {"_total": total}, self.node)

    def _refuse(self, dtype: Dtype) -> None:
        """Refuse a call that no fold stands for."""
        error, name, node = self.owner.error, self.name, self.node
        if node.args or node.keywords:
            receiver = ast.unparse(node.func).rpartition(".")[0]
            raise error(node, f"`{name}()` on a whole tensor takes no arguments: it reduces all of `{receiver}`")
        if self.ref.space is not Space.GLOBAL:
            raise error(node, f"`{name}()` on a block-shared array is not built: reduce a global tensor instead")
        self.owner.refuse_sub_byte(node, f"`{name}()` on a whole tensor", dtype)
        if not dtype.arithmetic:
            raise error(node, f"`{name}()` on a whole tensor needs a number type, got {dtype}")
        if name == "mean" and not (dtype.is_float or dtype.is_complex):
            raise error(node, f"`mean()` on a whole tensor takes floats, got {dtype}: convert with `.to()` first")

    def _refuse_canonical(self) -> None:
        """Refuse a tree that the target cannot fold bit for bit, or that some threads would miss."""
        owner, name = self.owner, self.name
        reason = canonical_refusal(owner.target, self.acc, "cg.times" if name == "prod" else "cg.plus")
        if reason is not None:
            raise owner.error(
                self.node,
                f"`{name}()` of {self.ref.type.dtype} is refused under reproducibility=portable on "
                f"{owner.target.arch}: {reason}. Instead: request reproducibility=native or repeatable, or reduce the "
                "tensor on the host",
            )
        if owner.target.loop_blocks and owner.guards and not is_library(owner.module):
            raise owner.error(
                self.node,
                f"`{name}()` on a whole tensor is a block barrier on this host, which every thread of the block must "
                "reach: reduce outside the `if`, or select the value after the reduction",
            )

    def _shuffle(self, path: str, value: Var, source: int) -> Expr:
        return self.owner.worked(f"warp.{path}(_value, {source})", {"_value": value}, self.node)

    def _shuffled(self, held: Var, total: Var) -> tuple[Var, Var]:
        """The tree of a warp, whose lanes read each other's totals; an empty lane takes its partner's."""
        out, span = self.owner.out, self.ops.span
        for distance in DISTANCES:
            partner = self._local("partner", self.acc, self._shuffle("shfl_xor", total, distance))
            partner_held = self._local("partner_held", I32, self._shuffle("shfl_xor", held, distance))
            both, alone = (
                If(self._holds(partner_held), (each,), (), span=span)
                for each in (self._joined(total, partner), self.ops.set(total, partner))
            )
            out.append(If(self._holds(held), (both,), (alone,), span=span))
            out.append(self.ops.set(held, Binary(I32, Op.OR, held, partner_held, span=span)))
        first = self._local("lane_zero", self.acc, self._shuffle("shfl", total, 0))
        return self._local("lane_zero_held", I32, self._shuffle("shfl", held, 0)), first

    def _stage(self, dtype: Dtype) -> TensorRef:
        """A shared array with a slot for each thread of a host block."""
        shared = self.owner.shared
        ref = TensorRef((f"shared{len(shared)}",), TensorType(dtype, 1), STAGE_THREADS, span=self.ops.span)
        shared.append(ref)
        self.owner.written.add(ref.path)
        return ref

    def _staged(self, rank: Var, held: Var, total: Var) -> None:
        """The same tree on a host, whose lanes are 32 consecutive threads of the block.

        Each turn reads what the partner staged on the turn before, and stages its own for the next in the other of
        two buffers."""
        out, span = self.owner.out, self.ops.span
        totals, marks = [self._stage(self.acc) for _ in range(2)], [self._stage(I32) for _ in range(2)]
        for turn in range(len(DISTANCES) + 1):
            if turn:
                out.append(Sync(span=span))
                partner = self._local("partner", I64, self.ops.of(Op.XOR, rank, DISTANCES[turn - 1]))
                before = (turn - 1) % 2
                partner_held = self._local("partner_held", I32, Load(I32, marks[before], (partner,), span=span))
                staged = self._local("partner_total", self.acc, Load(self.acc, totals[before], (partner,), span=span))
                joined, taken = self._joined(total, staged), self.ops.set(total, staged)
                absorbed = If(self._holds(held), (joined,), (taken,), span=span)
                out.append(If(self._holds(partner_held), (absorbed,), (), span=span))
                out.append(self.ops.set(held, Binary(I32, Op.OR, held, partner_held, span=span)))
            out.append(Store(totals[turn % 2], (rank,), total, span=span))
            out.append(Store(marks[turn % 2], (rank,), held, span=span))

    def _tree(self) -> Expr:
        """The canonical fold: each lane folds every 32nd element, and the lanes join by halves."""
        self._refuse_canonical()
        ops, rank = self.ops, self._coordinate("grid.thread_rank")
        thread = self._local("rank", I64, rank) if self.owner.target.loop_blocks else None
        lane = self._local("lane", I64, ops.of(Op.MOD, rank if thread is None else thread, REDUCTION_WARP))
        past = ops.of(Op.ADD, self.size, REDUCTION_WARP - 1)
        rounds = self._local("rounds", I64, ops.of(Op.DIV, past, REDUCTION_WARP))
        held = self._local("held", I32, Const(I32, 0, span=ops.span))
        total = self._local("lane_total", self.acc, self._identity())

        def taken(loaded: Expr) -> Stmt:
            first = ops.set(total, loaded), ops.set(held, Const(I32, 1, span=ops.span))
            return If(self._holds(held), (self._joined(total, loaded),), first, span=ops.span)

        self._fold(rounds, REDUCTION_WARP, lane, taken)
        if thread is None:
            held, total = self._shuffled(held, total)
        else:
            self._staged(thread, held, total)
        result = self._local("canonical", self.acc, self._identity())
        self.owner.out.append(If(self._holds(held), (ops.set(result, total),), (), span=ops.span))
        return result

    def emit(self) -> Expr:
        """Capture the fold into the statements of its owner, and give its value."""
        owner, node, span = self.owner, self.node, self.ops.span
        value = self._tree() if self.canonical else self._native()
        if self.name == "mean":
            value = Binary(self.acc, Op.DIV, value, owner.convert(self.acc, self.size, node), span=span)
        if owner.single_block is None:
            staged = STAGE_THREADS if self.canonical and owner.target.loop_blocks else 0
            owner.single_block = SingleBlock(self.name, self.size, span, canonical=self.canonical, staged=staged)
        return owner.convert(self.result, value, node)
