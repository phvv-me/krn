"""The rankings the pages print. A ranking counts only `correct` versions. A speedup is the reference route's median
over the version's on the same hardware line, and a fraction of speed of light is the version's own, each at its
largest correct size class, so every language is ranked even where its reference has no correct row. A win is the
fastest correct kernel of one slot, and the best known row of a slot is the fastest correct row of any other
language, which krn is ranked against."""

from collections.abc import Sequence

from .._values import value
from ..languages import Kind
from ..placement import RanOn
from .model import KRN, REFERENCES, Benchmarks, Figure, Measurement, base_of, fastest, geomean, ratio, verified_ratio

TIE = (
    0.05  # the band within which a speed ratio is a tie; no CONTRIBUTING rule fixes one, so the report states this one
)


@value
class Pair:
    """One language's figures for one example on one hardware line: its speedup over the reference route and its
    fraction of speed of light, each with the size class it was taken at, None where it has none."""

    host: str
    example: str
    language: str
    ran_on: RanOn
    speedup: Figure | None
    fraction: Figure | None


@value
class Win:
    """The fastest correct kernel of an example in one slot, with its margin over the runner-up and over the reference;
    the best known row of the slot with krn's median over it; and the planned gold standard, its row in the slot
    whatever its status, with krn's median over it. `winner` and `best` are None where no such row is correct, and
    `planned` where the slot has no row of the gold language."""

    host: str
    size: str
    ran_on: RanOn
    winner: Measurement | None
    margin: float | None
    over_reference: float | None
    best: Measurement | None
    krn_vs_best: float | None
    gold: str | None
    planned: Measurement | None
    krn_vs_gold: float | None


def pairs(bench: Benchmarks) -> list[Pair]:
    """The figures of every lane on every example, one pair for each example with a speedup or a fraction."""
    found = [
        Pair(
            host=host,
            example=example,
            language=language,
            ran_on=ran_on,
            speedup=bench.speedup_of(host, example, language, ran_on),
            fraction=bench.fraction_of(host, example, language, ran_on),
        )
        for host, ran_on, language in bench.lanes
        for example in bench.examples
    ]
    return [pair for pair in found if pair.speedup is not None or pair.fraction is not None]


def language_order(bench: Benchmarks, found: Sequence[Pair]) -> list[str]:
    """The languages in report order. Kernel languages come before library references. Within a kind, a family (a
    language and its tuned variants) ranks by its geomean speedup over the reference route on the GPUs, then on the
    CPUs, highest first; a family with no figure follows, and ties go to the name. A tuned variant follows its base.
    krn is never moved up for its own result."""

    def score(language: str) -> tuple[bool, bool, float, bool, float, str, bool, str]:
        family = base_of(language)
        gpu = geomean(_speeds(found, family, RanOn.GPU))
        cpu = geomean(_speeds(found, family, RanOn.CPU))
        return (
            bench.kinds[language] is Kind.LIBRARY,
            gpu is None,
            -(gpu or 0.0),
            cpu is None,
            -(cpu or 0.0),
            family,
            language != family,
            language,
        )

    return sorted(bench.languages, key=score)


def wins(bench: Benchmarks, example: str) -> list[Win]:
    """The fastest correct kernel of each machine's slot on each device, with the margins the page prints."""
    return [
        _win(bench, example, host, size, ran_on)
        for host in bench.hosts
        for size in bench.sizes(host, example)
        for ran_on in sorted({m.line for m in bench.recorded(host, example, size)})
    ]


def _speeds(found: Sequence[Pair], family: str, ran_on: RanOn) -> list[float]:
    return [
        pair.speedup.number
        for pair in found
        if pair.ran_on is ran_on and pair.speedup is not None and base_of(pair.language) == family
    ]


def _win(bench: Benchmarks, example: str, host: str, size: str, ran_on: RanOn) -> Win:
    slot = {m.language: m for m in bench.recorded(host, example, size) if m.line is ran_on}
    reference = slot.get(REFERENCES[ran_on])
    kernels = fastest(m for m in slot.values() if m.kind is Kind.KERNEL and m.verified)
    winner = kernels[0] if kernels else None
    runner = kernels[1] if len(kernels) > 1 else None
    best = bench.known(host, example, size, ran_on)
    gold = bench.gold_language(host, example, ran_on)
    planned = slot.get(gold) if gold is not None else None
    return Win(
        host=host,
        size=size,
        ran_on=ran_on,
        winner=winner,
        margin=ratio(runner, winner),
        over_reference=verified_ratio(reference, winner),
        best=best,
        krn_vs_best=verified_ratio(slot.get(KRN), best),
        gold=gold,
        planned=planned,
        krn_vs_gold=verified_ratio(slot.get(KRN), planned),
    )
