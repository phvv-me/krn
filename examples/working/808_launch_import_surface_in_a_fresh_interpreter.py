"""The public names resolve in a fresh interpreter, none is private, and no vendor runtime package comes in with them

A fresh interpreter imports `krn` and reports three things: every name in `krn.__all__` resolves, the names a program
uses first (device, devices, kernel, Vector, Run, configure, items, T) are present, and the modules it holds include
no Metal bindings and no cuda-python package. No name in `krn.__all__` starts with an underscore, so private runtime
modules stay behind the public names. Not shown: a CPU-only install with no GPU wheels, and the missing-backend
diagnostic, which needs a host without the backend; and krn's own CUDA backend modules, which load on import, so no
assertion claims they stay unloaded.

Milestone: 8
Topics: public surface, __all__, fresh interpreter, lazy vendor packages
Needs: 000_baseline_hash_integers_on_a_device
"""

import json
import logging
import subprocess
import sys

log = logging.getLogger("808_launch_import_surface_in_a_fresh_interpreter")
REQUESTED = ("device", "devices", "kernel", "Vector", "Run", "configure", "items", "T")
PROBE = """
import json, sys
import krn
print(json.dumps({
    "all": list(krn.__all__),
    "missing": [name for name in krn.__all__ if not hasattr(krn, name)],
    "requested": [name for name in sys.argv[1:] if not hasattr(krn, name)],
    "modules": sorted(sys.modules),
}))
"""
VENDOR_MODULES = ("Metal", "cuda")


def main() -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-c", PROBE, *REQUESTED], capture_output=True, text=True, timeout=120, check=True
    )
    observed = json.loads(result.stdout)
    assert observed["missing"] == [], observed["missing"]
    assert observed["requested"] == [], observed["requested"]
    private = [name for name in observed["all"] if name.startswith("_")]
    assert private == [], private
    for module in VENDOR_MODULES:
        assert module not in observed["modules"], f"import krn loaded {module}"
    log.info(
        "[inspect] krn.__all__ holds %d names, all resolve, none private; requested names present", len(observed["all"])
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
