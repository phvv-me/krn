"""The compile-time performance diagnostics, one row each.

The caller measures each fact for the target: the device compiler for the registers and spills of NVIDIA and AMD, the
access pattern for reuse, false sharing and banks, and the driver for the subgroup width it runs. A row whose fact is
missing is unknown, so a kernel nobody measured is never reported clean. Each judge reads only the facts its row names.
"""

from collections.abc import Mapping

from .models import Fact
from .rule import Rule


def _registers(facts: Mapping[str, Fact]) -> str | None:
    if facts["registers"] < facts["register_limit"]:
        return None
    return f"uses {facts['registers']:g} of {facts['register_limit']:g} registers per thread, at the cap"


def _spills(facts: Mapping[str, Fact]) -> str | None:
    if facts["spilled_bytes"] <= 0:
        return None
    return f"spills {facts['spilled_bytes']:g} bytes to local memory"


def _cache_reuse(facts: Mapping[str, Fact]) -> str | None:
    if facts["global_reads_per_element"] <= 1:
        return None
    return f"reads each element from global memory {facts['global_reads_per_element']:g} times on average"


def _false_sharing(facts: Mapping[str, Fact]) -> str | None:
    if facts["blocks_per_line"] <= 1:
        return None
    return f"{facts['blocks_per_line']:g} blocks write into one cache line"


def _index_width(facts: Mapping[str, Fact]) -> str | None:
    limit = 2 ** (int(facts["index_bits"]) - 1) - 1
    if facts["max_index"] <= limit:
        return None
    reach, bits = int(facts["max_index"]), int(facts["index_bits"])
    return f"linear index reaches {reach}, past the {bits}-bit index range {limit}"


def _bank_conflicts(facts: Mapping[str, Fact]) -> str | None:
    if facts["conflict_degree"] <= 1:
        return None
    return f"shared memory access is a {facts['conflict_degree']:g}-way bank conflict"


def _subgroup_width(facts: Mapping[str, Fact]) -> str | None:
    assumed, device, threads = facts["assumed_width"], facts["device_width"], facts["threads"]
    if assumed != device:
        return f"assumes {assumed:g} lanes per subgroup, the device runs {device:g}"
    if threads % device:
        return f"{threads:g} threads per block do not fill whole subgroups of {device:g}"
    return None


RULES: tuple[Rule, ...] = (
    Rule(
        id="registers",
        severity="warning",
        facts=("registers", "register_limit"),
        targets=("nv", "amd"),
        suggested_fix="use a smaller tile or fewer live values",
        reproducer="tests/diagnostics/reproducers/registers.py",
        judge=_registers,
    ),
    Rule(
        id="spills",
        severity="warning",
        facts=("spilled_bytes",),
        targets=("nv", "amd"),
        suggested_fix="use fewer live values or split the kernel",
        reproducer="tests/diagnostics/reproducers/spills.py",
        judge=_spills,
    ),
    Rule(
        id="cache-reuse",
        severity="note",
        facts=("global_reads_per_element",),
        targets=("nv", "amd", "apple", "intel"),
        suggested_fix="stage the tile in shared memory or keep the loaded values in registers",
        reproducer="tests/diagnostics/reproducers/cache_reuse.py",
        judge=_cache_reuse,
    ),
    Rule(
        id="false-sharing",
        severity="warning",
        facts=("blocks_per_line",),
        targets=("nv", "amd", "apple", "intel"),
        suggested_fix="pad each block's output to whole cache lines or partition the output by line",
        reproducer="tests/diagnostics/reproducers/false_sharing.py",
        judge=_false_sharing,
    ),
    Rule(
        id="index-width",
        severity="error",
        facts=("index_bits", "max_index"),
        targets=("nv", "amd", "apple", "intel"),
        suggested_fix="index with 64-bit integers, or split the launch so every linear index fits",
        reproducer="tests/diagnostics/reproducers/index_width.py",
        judge=_index_width,
    ),
    Rule(
        id="bank-conflicts",
        severity="warning",
        facts=("conflict_degree",),
        targets=("nv", "amd", "apple"),
        suggested_fix="pad the row stride of the shared tile or swizzle its layout",
        reproducer="tests/diagnostics/reproducers/bank_conflicts.py",
        judge=_bank_conflicts,
    ),
    Rule(
        id="subgroup-width",
        severity="warning",
        facts=("assumed_width", "device_width", "threads"),
        targets=("nv", "amd", "apple", "intel"),
        suggested_fix="take the width from warp.size() or pick a block size that fills whole subgroups",
        reproducer="tests/diagnostics/reproducers/subgroup_width.py",
        judge=_subgroup_width,
    ),
)
