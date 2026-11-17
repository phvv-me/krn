"""
A kernel family picks the variant its rules name on each target, and audit refuses two rules that tie on one target

A family starts from a portable kernel that every target runs, and a variant pinned to an architecture beats it there.
`audit` runs the selection over a list of targets and returns the variant each one gets, so a table of choices is
checked in one call. Two variants that match the same target with equal specificity are an error that names the family,
the target and the tie, and audit raises it rather than picking one. Not shown: the GEMM families of the dense examples
and their hardware tables (sm_100a, gfx942 and the others), which belong to the dense library, and the precision ladder,
which example 630 already asserts.

Milestone: 0
Topics: kernel families, variant rules, audit over targets, AmbiguousVariant, selection by architecture
Needs: 018_baseline_read_static_facts_of_the_target
"""

import logging
from dataclasses import dataclass

from krn import AmbiguousVariant, block, family
from krn import types as T
from krn.facts.targets import Target

log = logging.getLogger("027_baseline_family_audit_picks_and_refuses_ties")


@dataclass(frozen=True, slots=True, kw_only=True)
class Scale:
    factor: float = 1.0


@family
def scale(spec: Scale, x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols]


@scale.variant(arch={"sm_90a"})
def scale_hopper(spec: Scale, x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * spec.factor


@family
def tied(spec: Scale, x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols]


@tied.variant(arch={"apple_m4"})
def tied_first(spec: Scale, x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols]


@tied.variant(arch={"apple_m4"})
def tied_second(spec: Scale, x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * 2.0


def main() -> None:
    targets = [Target.of("sm_90a"), Target.of("apple_m4"), Target.of("neon"), Target.of("gfx942")]
    chosen = scale.audit(targets)
    assert chosen == {"sm_90a": "scale_hopper", "apple_m4": "portable", "neon": "portable", "gfx942": "portable"}, (
        chosen
    )
    log.info("[inspect] the variant each target gets: %s", chosen)

    try:
        tied.audit([Target.of("apple_m4")])
    except AmbiguousVariant as error:
        assert "tied on apple_m4" in str(error) and "tie" in str(error), str(error)
        log.info("[inspect] two rules that tie are refused: %s", error)
    else:
        raise AssertionError("two rules that tie were picked without an error")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
