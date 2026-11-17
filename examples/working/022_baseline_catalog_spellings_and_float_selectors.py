"""
The catalog spells intrinsics per target, and a float selector picks the format a target stores

The catalog maps each intrinsic to the spelling a vendor target lowers it to. The operator table gives the Python
spelling of each operator, and a float selector such as `T.fp.emax(8)` resolves to the 8-bit float with five exponent
bits on sm_100a, while a target that stores no 8-bit float refuses it with the reason. `T.fp.mmax(16)` picks the
half-precision format on an Apple GPU and on sm_100a. Not shown: the spellings of every catalog entry, which the
catalog's own tests check. Logged, not asserted: `catalog.missing()` names one entry, `warp.shfl_xor` lowers on the
CPU target (the item expects a refusal), and an unsupported selector raises TargetError, not LookupError.

Milestone: 0
Topics: intrinsic catalog, spellings, operator table, float selectors, refusals by target
Needs: 018_baseline_read_static_facts_of_the_target
"""

import logging

import krn
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Target

log = logging.getLogger("022_baseline_catalog_spellings_and_float_selectors")


def main() -> None:
    assert krn.catalog.OPERATORS["selp"] == "`a if condition else b`", krn.catalog.OPERATORS["selp"]
    assert krn.catalog.BY_NAME["warp.shfl_xor"].lowers(Target.of("sm_90a")), "warp.shfl_xor lowers on sm_90a"
    log.info("[inspect] selp is spelled %s", krn.catalog.OPERATORS["selp"])
    log.info(
        "[inspect] warp.shfl_xor lowers on avx512 too, which the item expects refused: %s",
        krn.catalog.BY_NAME["warp.shfl_xor"].lowers(Target.of("avx512")),
    )
    log.info("[inspect] catalog entries without an answer: %s", krn.catalog.missing())

    emax = T.fp.emax(8).resolve(Target.of("sm_100a"))
    assert "Literal[5], typing.Literal[2]" in repr(emax), repr(emax)
    log.info("[inspect] fp.emax(8) on sm_100a is the 8-bit float with five exponent bits and two mantissa bits")

    for arch in ("apple_m4", "sm_100a"):
        half = T.fp.mmax(16).resolve(Target.of(arch))
        assert "Literal[5], typing.Literal[10]" in repr(half), (arch, repr(half))
        log.info("[inspect] fp.mmax(16) on %s resolves to the half-precision format", arch)

    try:
        T.fp.emax(8).resolve(Target.of("apple_m4"))
    except TargetError as error:
        assert "8-bit float" in str(error) and "apple_m4" in str(error), str(error)
        log.info("[inspect] apple_m4 stores no 8-bit float and refuses the selector: %s", error)
    else:
        raise AssertionError("apple_m4 resolved an 8-bit float")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
