from krn import catalog
from krn._internals.compat import Matrix
from krn._internals.compat.analyze import Probe, analyze, catalog_feature, catalog_judge, function_probes, type_probes
from krn.facts.targets import all_targets


def analyzed() -> Matrix:
    """The matrix of every catalog row, every krn.math and krn.lang.nv SIMD function, and every number and packed type,
    as the compiler decides it, before any hardware run is added."""
    probes = [*_catalog_probes(), *function_probes(), *type_probes()]
    generated_from = {
        "generator": "tests/helpers/compat/matrix.py",
        "catalog_entries": str(len(catalog.ENTRIES)),
        "measured": "none in this tree; the v3 device runs are archived in the lake (compat-v3-2026-11-13)",
    }
    return analyze(probes, all_targets(), generated_from)


def _catalog_probes() -> list[Probe]:
    """One probe per catalog entry, judged by its spelling."""
    return [Probe(feature=catalog_feature(entry), judge=catalog_judge(entry)) for entry in catalog.ENTRIES]
