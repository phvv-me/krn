import os
import subprocess
import sys
from pathlib import Path


def test_new_process_uses_defaults_and_explicit_scoped_settings(tmp_path: Path) -> None:
    """Stale launch environments cannot change a new interpreter's settings or appear in its debug snapshot."""
    old = dict.fromkeys(
        ("KRN_TARGET", "KRN_CACHE_DIR", "KRN_DEBUG_KEEP", "KRN_DEBUG_DUMP_DIR", "KRN_DEBUG_DIAG"), "invalid-seed"
    )
    script = """
import sys
from pathlib import Path
import krn
from krn.runtime.settings import current_settings

assert current_settings() == krn.Settings()
root = Path(sys.argv[1])
krn.configure(cache_dir=root)
with krn.configure(target="neon", **{"debug.keep": frozenset({"steps"}), "debug.dump_dir": root}):
    settings = current_settings()
    assert settings.run.target == "neon" and settings.debug.dump_dir == root
    assert settings.debug.keep == {krn.debug.Artifact.STEPS}
    snapshot = krn.debug.snapshot()
    assert snapshot.settings == settings.key and not snapshot.environment
assert current_settings().run.target is None and not current_settings().debug.keep
assert current_settings().cache.path == root
"""
    child = os.environ | old | {"PYTHONPATH": os.pathsep.join(sys.path)}  # the krn under test, not the installed one
    subprocess.run([sys.executable, "-s", "-P", "-c", script, str(tmp_path)], env=child, check=True, timeout=60)
