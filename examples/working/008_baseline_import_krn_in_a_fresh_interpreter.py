"""Importing krn loads no Metal bindings and no cuda-python package, measured in a fresh interpreter

A process that already ran a kernel hides what an import loads, so this example starts `python -I -c "import krn"` in
a subprocess and reads the modules that process holds. The Metal bindings, the Metal backend module and the cuda-
python package are absent once `import krn` returns, so no vendor runtime starts for a program that never launches on
it. The check covers the vendor packages only. Not shown: that no device was opened by the import, which the module
list cannot show, and that krn's own CUDA backend modules stay unloaded: they load on import, so no assertion claims
it.

Milestone: 0
Topics: imports, fresh interpreter, native backends, lazy vendors
Needs: 000_baseline_hash_integers_on_a_device
"""

import json
import logging
import subprocess
import sys

log = logging.getLogger("008_baseline_import_krn_in_a_fresh_interpreter")
PROBE = """
import json, sys
import krn
print(json.dumps({"modules": sorted(sys.modules)}))
"""
VENDOR_MODULES = ("Metal", "cuda", "torch", "numba", "cupy")


def loaded_by_import() -> set[str]:
    result = subprocess.run(
        [sys.executable, "-I", "-c", PROBE], capture_output=True, text=True, timeout=120, check=True
    )
    return set(json.loads(result.stdout)["modules"])


def main() -> None:
    loaded = loaded_by_import()
    for module in VENDOR_MODULES:
        assert module not in loaded, f"import krn loaded {module}"
    assert "krn._internals.apple.runtime" not in loaded, "import krn loaded the Apple backend's runtime module"
    log.info("[inspect] a fresh import of krn holds %d modules and none of %s", len(loaded), ", ".join(VENDOR_MODULES))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
