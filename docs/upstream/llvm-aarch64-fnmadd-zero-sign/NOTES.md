# LLVM 22.1.0, AArch64: `-(a * b + c)` loses the sign of an exact zero

Seen 2026-12-24 with llvmlite 0.50.0. Not filed. At level 2 the back end turns `fneg (fma a, b, c)` into `fnmadd`,
which computes `(-a) * b - c`. An exact zero then rounds to +0.0, and the negated sum is -0.0. The IR holds no
fast-math flag, so the fold needs `nsz`. Level 0 keeps `fmadd` and `fneg` and is right.

- `repro.ll` and `run.py` show it. `repro.out.txt` is an M4 Pro.
- Next: run `repro.ll` through LLVM trunk, then search llvm/llvm-project for `fnmadd` and signed zero before filing.
