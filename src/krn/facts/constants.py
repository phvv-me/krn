"""The relative whose measured schedule rules an architecture follows, by operation, where nobody tuned its own.

`tests/hardware/adopt.py` writes these rows from its screen and they are never written by hand. On the adopting device
it times each operation under the rules of every tuned architecture, drops a relative under which any result fails its
check, and keeps the one with the highest geometric-mean speed over the screened cells. A rule picks among kernels the
adopter compiles and runs itself; what a target can run at all is read from the target, never from here. The tool
rewrites this file from `ADOPTED` to its end, so the table stays its last statement."""

from collections.abc import Mapping

ADOPTED: Mapping[str, Mapping[str, str]] = {
    "attention": {"apple_m5": "apple_m4", "sm_89": "sm_120a", "sm_90a": "sm_86"},
    "spmm": {"apple_m5": "apple_m4", "sm_90a": "sm_120a"},
    "syrk": {"sm_90a": "sm_86"},
}
