"""Legalization rows: a planned node to the nodes a target spells.

A row is keyed by a planned node's class and its variant (the op, mode or function name that tells one node of a class
from another), and restricted like an operation row (`operation.Rule`): target classes, named architectures, an arch
minimum, required features, operand dtypes and reproducibility modes. The best row of a node is the one `rank` puts
last, in the order `operation._rank` uses for its own rows, so a table of target rows reads like a table of operation
rows. Two rows of equal rank that could match one node are refused when the second is registered (ir-levels rule 3).
A class with no row at all is spelled directly by every target; a class with rows refuses a node none of them matches.

A guard (a test of the node itself: its width, a lane every lane shares, a note) cannot be ranked, so two guarded rows
of one class that tie on everything else count as overlapping and are refused: give a pair of guarded rows different
variants, dtypes or a rank term, or put the test inside one row and let it return None to keep the node.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum, auto
from typing import TYPE_CHECKING, cast

from ....compiler.contract import Reproducibility
from ....compiler.dtypes import Dtype
from ....errors import TargetError
from ....facts.targets import Feature, Level, Target, all_targets
from ...dataclass import value
from ...operation import AmbiguousLowering, Rule
from ...operation import overlaps as rule_overlaps
from ...operation import rank as rule_rank
from .. import ops
from ..builder import Builder
from ..context import Refusal
from ..ops import Op
from ..types import FactType, FragType, element
from ..values import ConstValue, Value

if TYPE_CHECKING:
    from ....errors import Span


@value
class Site:
    """What a row reads about the kernel it rewrites: the target, the reproducibility the kernel promises, its block's
    threads, and the value of every constant, so a row can tell a lane operand every lane shares from one that differs.
    `source` is the node being rewritten as the kernel had it, with the planned types its renamed copy has lost."""

    target: Target
    reproducibility: Reproducibility
    threads: int
    consts: Mapping[Value, ConstValue]
    source: Op | None = None

    def uniform(self, operand: Value) -> bool:
        """Whether every lane holds `operand`'s value: it is a constant."""
        return operand in self.consts


type Result = tuple[Value, ...] | None  # the values that replace a node's results, or None: the node stays as it is
type Rewrite = Callable[[Builder, Op, Site], Result]
type Guard = Callable[[Op, Site], bool]


class Direct(StrEnum):
    """The action of a row that keeps its node, which the target spells itself."""

    KEEP = auto()


@value
class Refused:
    """The action of a row that says the hardware has no form of its node: a refusal naming the target, why and what to
    do instead."""

    feature: str
    reason: str
    instead: str


@value
class Row:
    """One legalization: `kind` and `variants` pick the planned nodes, `rule` the targets, `guard` the nodes a rule
    cannot tell apart (an operand's width, a lane that every lane shares), `action` what it becomes."""

    name: str
    kind: type[Op]
    rule: Rule
    variants: frozenset[str] | None
    guard: Guard | None
    action: Rewrite | Refused | Direct
    note: str = ""

    def __str__(self) -> str:
        return self.name


@value
class Key:
    """What a node is, to the table: its class, variant and value dtype, on a target under a reproducibility mode."""

    kind: type[Op]
    variant: str | None
    dtype: Dtype | None
    target: Target
    reproducibility: Reproducibility


def variant_of(op: Op) -> str | None:
    """The variant of a planned node: what tells it from the others of its class. A collective's variant names its
    scope, so a row for the group never answers a node over the block."""
    match op:
        case ops.Shuffle(mode=mode):
            return mode.value
        case ops.Reduce(kinds=kinds, scope=scope):
            combine = kinds[0].combine if len(kinds) == 1 else None  # a plain one-value reduction, else a tuple
            return f"{'tuple' if combine is None else combine.value}.{scope.value}"
        case ops.Scan(op=combine, scope=scope):
            return f"{combine.value}.{scope.value}"
        case ops.Vote(kind=kind, scope=scope):
            return f"{kind.value}.{scope.value}"
        case ops.Ballot(scope=scope):
            return scope.value
        case ops.Match(kind=kind):
            return kind.value
        case ops.Barrier(scope=scope):
            return scope.value
        case ops.Atomic(op=atomic):
            return atomic.value
        case ops.Intrinsic(name=name):
            return name.partition(".")[0]  # its family: libm, fast, rounded, table, header
        case ops.Math(fn=fn):
            return fn.value
        case ops.FragLoad(results=(result,)):
            assert isinstance(result.type, FragType), f"{result.type} is not a fragment type"
            return result.type.role.value
        case _:
            return None


def dtype_of(op: Op) -> Dtype | None:
    """The dtype the node works on: its first operand's element, or its result's where it has no operand."""
    return next((element(v.type) for v in (*op.operands(), *op.results) if not isinstance(v.type, FactType)), None)


def rank(row: Row) -> tuple[int, ...]:
    """The order of rows that answer one node, the last one first: the rank of its rule, as `operation.rank` gives it
    to an operation's row, then a guard, then the narrower set of variants."""
    return (
        *rule_rank(row.rule),
        int(row.guard is not None),
        -(len(row.variants) if row.variants is not None else 1 << 16),
    )


def overlaps(a: Row, b: Row) -> bool:
    """Whether one node could match both rows. Conservative: a guard is unknown, so two guarded rows overlap."""
    shared = a.variants is None or b.variants is None or bool(a.variants & b.variants)
    return shared and rule_overlaps(a.rule, b.rule)


def _admits(row: Row, key: Key, op: Op, site: Site) -> bool:
    rule, target = row.rule, key.target
    return (
        (not rule.targets or isinstance(target, rule.targets))
        and (not rule.archs or target.arch in rule.archs)
        and (rule.minimum is None or rule.minimum.matches(target))
        and rule.requires <= target.features
        and (rule.operands is None or key.dtype in rule.operands)
        and (row.variants is None or key.variant in row.variants)
        and (rule.reproducibility is None or key.reproducibility in rule.reproducibility)
        and (row.guard is None or row.guard(op, site))
    )


class Table:
    """The rows of every planned class, ranked and checked at registration."""

    def __init__(self) -> None:
        self._rows: dict[type[Op], list[Row]] = defaultdict(list)

    def add(self, row: Row) -> Row:
        """Register a row, refusing one that ties a row of its class on rank and could match the same node."""
        for other in self._rows[row.kind]:
            if rank(other) == rank(row) and overlaps(other, row):
                names = ", ".join(cls.__name__ for cls in row.rule.targets) or "any target"
                raise AmbiguousLowering(
                    f"{row.kind.__name__}: rows `{other}` and `{row}` for {names} tie on target, minimum, dtypes, "
                    "variants and modes, so neither is more specific, and a node would take one by accident. "
                    "Instead: give one a `minimum=` the other lacks, name fewer dtypes or variants in it, or remove one"
                )
        self._rows[row.kind].append(row)
        return row

    def rows(self, kind: type[Op]) -> tuple[Row, ...]:
        return tuple(self._rows.get(kind, ()))

    def kinds(self) -> frozenset[type[Op]]:
        return frozenset(self._rows)

    def resolve(self, op: Op, site: Site) -> Row | None:
        """The row of `op` on its site's target: None where its class has no rows (every target spells it itself), else
        the best row. A class with rows and no match is `Refusal`: the node has no legal form in this table yet."""
        if (candidates := self._rows.get(type(op))) is None:
            return None
        key = Key(
            kind=type(op),
            variant=variant_of(op),
            dtype=dtype_of(op),
            target=site.target,
            reproducibility=site.reproducibility,
        )
        if matches := [row for row in candidates if _admits(row, key, op, site)]:
            return max(matches, key=rank)
        named = " ".join(part for part in (type(op).__name__, key.variant, f"on {key.dtype}") if part)
        raise Refusal(
            named,
            f"no legalization row for {site.target.arch} (the rows of this node: "
            f"{', '.join(sorted({r.name for r in candidates}))})",
            op.span,
        )

    def coverage(self, targets: Iterable[Target] | None = None) -> dict[type[Op], dict[str, list[str]]]:
        """For each class with rows, the architectures each row serves: which targets of `all_targets` match its rule.
        A gap shows as a target no row of a class names. Read by the integrator's gate, never by a launch."""
        found: dict[type[Op], dict[str, list[str]]] = {}
        for kind, rows in self._rows.items():
            found[kind] = {
                row.name: [t.arch for t in (targets or all_targets()) if _rule_admits(row.rule, t)] for row in rows
            }
        return found


def _rule_admits(rule: Rule, target: Target) -> bool:
    return (
        (not rule.targets or isinstance(target, rule.targets))
        and (not rule.archs or target.arch in rule.archs)
        and (rule.minimum is None or rule.minimum.matches(target))
        and rule.requires <= target.features
    )


TABLE = Table()


def _rule(
    targets: tuple[type[Target], ...],
    archs: Iterable[str],
    minimum: Level | None,
    requires: Iterable[Feature],
    dtypes: Iterable[Dtype] | None,
    modes: Iterable[Reproducibility] | None,
) -> Rule:
    if bad := [t for t in targets if not (isinstance(t, type) and issubclass(t, Target))]:
        raise TypeError(f"rows name target classes, got {bad}: name the class and use minimum=NV[80] for a level")
    return Rule(
        targets=targets,
        archs=frozenset(archs),
        minimum=minimum,
        requires=frozenset(requires),
        operands=None if dtypes is None else frozenset(dtypes),
        reproducibility=None if modes is None else frozenset(modes),
    )


def row[N: Op](
    kind: type[N],
    name: str,
    *targets: type[Target],
    variants: Iterable[str] | None = None,
    archs: Iterable[str] = (),
    minimum: Level | None = None,
    requires: Iterable[Feature] = (),
    dtypes: Iterable[Dtype] | None = None,
    modes: Iterable[Reproducibility] | None = None,
    guard: Callable[[N, Site], bool] | None = None,
    note: str = "",
) -> Callable[[Callable[[Builder, N, Site], Result]], Callable[[Builder, N, Site], Result]]:
    """Register the rewrite it decorates as the row `name` for nodes of `kind`: `@row(Shuffle, "nv.shfl_sync", NV)`. The
    rewrite takes the builder, the node (its operands already renamed) and the site, and returns the values that
    replace the node's results, in order, or None to keep the node."""

    def register(action: Callable[[Builder, N, Site], Result]) -> Callable[[Builder, N, Site], Result]:
        # The table calls an action only for a node of `kind`, so a rewrite typed for N is called with an N: the cast
        # names that, which a checker cannot follow through a table keyed by class.
        TABLE.add(
            Row(
                name=name,
                kind=kind,
                rule=_rule(targets, archs, minimum, requires, dtypes, modes),
                variants=None if variants is None else frozenset(variants),
                guard=cast(Guard | None, guard),
                action=cast(Rewrite, action),
                note=note,
            )
        )
        return action

    return register


def keep(
    kind: type[Op],
    name: str,
    *targets: type[Target],
    variants: Iterable[str] | None = None,
    archs: Iterable[str] = (),
    minimum: Level | None = None,
    requires: Iterable[Feature] = (),
    dtypes: Iterable[Dtype] | None = None,
    modes: Iterable[Reproducibility] | None = None,
) -> Row:
    """A row that keeps its node: the target spells it directly."""
    return TABLE.add(
        Row(
            name=name,
            kind=kind,
            rule=_rule(targets, archs, minimum, requires, dtypes, modes),
            variants=None if variants is None else frozenset(variants),
            guard=None,
            action=Direct.KEEP,
        )
    )


def refuse(
    kind: type[Op],
    name: str,
    *targets: type[Target],
    reason: str,
    instead: str,
    variants: Iterable[str] | None = None,
    archs: Iterable[str] = (),
    minimum: Level | None = None,
    requires: Iterable[Feature] = (),
    dtypes: Iterable[Dtype] | None = None,
    modes: Iterable[Reproducibility] | None = None,
) -> Row:
    """A row that says the hardware has no form of the node: `TargetError` with the reason and the way out, as today's
    `refuse(...)` rows of an operation."""
    return TABLE.add(
        Row(
            name=name,
            kind=kind,
            rule=_rule(targets, archs, minimum, requires, dtypes, modes),
            variants=None if variants is None else frozenset(variants),
            guard=None,
            action=Refused(feature=name, reason=reason, instead=instead),
        )
    )


def refusal(action: Refused, target: Target, span: Span | None) -> TargetError:
    """The error of a refusing row, named for the target, as every refusal of krn says what, where, why and instead."""
    return TargetError(action.feature, target.arch, action.reason, action.instead, span=span)
