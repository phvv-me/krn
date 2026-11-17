"""The coverage matrix of the device intrinsics is generated from the catalog: it has a row for every catalog entry, and
the checked-in file is what the generator renders. Device-free: it reads the catalog and the file, on any host."""

from krn._internals.spec.intrinsics import DOC, missing, render
from krn.facts.catalog import ENTRIES


def test_every_catalog_entry_has_a_row_in_the_checked_in_matrix() -> None:
    assert missing(ENTRIES, DOC.read_text()) == []


def test_the_checked_in_matrix_is_what_the_catalog_renders() -> None:
    assert DOC.read_text() == render(), "run `python -m krn._internals.spec.intrinsics` and commit the table"
