"""The opaque-instruction table: every entry names its documented behavior and source, none claims portable equality,
each device runs the opaque compute its own target names for accumulation (the Apple GPU its simdgroup matrices, a CPU
none), and an entry cannot claim portable equality without recovered evidence."""

import pytest

import krn
from krn.facts.opacity import OPAQUE, OpaqueBehavior, Provenance, opaque_for
from krn.facts.targets import CPU, NV, Apple, Opaque, Target

EXPECTED_ACCUMULATE: dict[type[Target], str | None] = {
    Apple: "Apple simdgroup_matrix",
    NV: "mma.sync f16 and bf16",
    CPU: None,
}


def test_every_entry_documents_its_source_and_none_claims_portable_equality() -> None:
    assert all(entry.documented and entry.source for entry in OPAQUE)
    assert not any(entry.portable_equal for entry in OPAQUE)


def test_each_device_runs_the_opaque_compute_of_its_own_target() -> None:
    for device in krn.devices():
        entry = opaque_for(device.target, "accumulate")
        assert (entry.name if entry else None) == EXPECTED_ACCUMULATE[type(device.target)], str(device.target.arch)


def test_a_hopper_target_runs_mma_sync_and_an_avx512_target_runs_no_opaque_compute() -> None:
    entry = opaque_for(Target.of("sm_90a"), "accumulate")
    assert entry is not None
    assert entry.name == "mma.sync f16 and bf16"
    assert opaque_for(Target.of("avx512"), "accumulate") is None


def test_portable_equality_without_recovered_evidence_is_refused() -> None:
    with pytest.raises(ValueError, match="portable_equal needs recovered evidence"):
        OpaqueBehavior(
            name="claimed",
            operation="accumulate",
            compute=Opaque.MMA_SYNC,
            provenance=Provenance.DOCUMENTED,
            documented="documented",
            source="PTX ISA",
            portable_equal=True,
        )
