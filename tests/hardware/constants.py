"""What the adoption screen and the race share."""

OPERATIONS = {"attention": ("S5_attn", "n"), "spmm": ("S4_spmm", "n"), "syrk": ("S6_syrk", "m")}
SESSION = {
    "PYTHONPATH": "tests/bench/harness/src:src:tests/bench/common/py:.",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
}
