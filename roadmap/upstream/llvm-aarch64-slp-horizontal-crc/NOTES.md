# LLVM 22.1.0, AArch64: SLP's horizontal reduction makes a bitwise CRC loop 2.3 times slower

Seen 2026-12-07; not filed. The SLP vectorizer folds four of a bitwise CRC's eight steps a byte into a vector XOR
reduction: the loop-carried state moves into a vector register (`dup`), through `and`, `cmeq`, `bic`, a horizontal
`ext` and `eor`, and back (`fmov`, `lsr`), with two constant-pool vectors loaded again every byte. The loop's
throughput is its carried chain's latency, so the round trip doubles it. With horizontal reductions off
(`-slp-vectorize-hor=false`) the loop stays scalar and as fast as without SLP.

- `repro.ll`: zlib's CRC-32 one bit at a time, written by hand, with no table.
- `run.py`: llvmlite alone; optimizes at speed 3 in one of three modes, counts the vector operands of the
  assembly, checks the result against `zlib.crc32` and times 16 MiB. `repro.out.txt`: two rounds on gold's GB10
  (llvmlite 0.50.0, LLVM 22.1.0, `aarch64-unknown-linux-gnu`): 41 ms scalar, 94 to 97 ms with SLP, 41 to 42 ms with
  SLP and no horizontal reductions. `repro-slp.s` and `repro-vertical.s` are the two assemblies.
- Where krn met it: `cpu-slp.diff` turned SLP on for the CPU (the stacked product doubled), and on Grace H2's
  `crc32_blocks` took 1.9 to 2 times as long at every size (`krn-check-1206-cpu-slp`, PBS 4412672; gold 2.66 ms
  against 5.39). `crc-*.ll` and `crc-*.s` are that kernel's printed module and its assembly without SLP (`noslp`),
  with it (`a`) and with it but no horizontal reductions (`opt`).
- Workaround: `cpu-slp.diff` sets `-slp-vectorize-hor=false` once a process (`jit._vertical`).
- Before filing: run `repro.ll` through LLVM trunk's `opt -O2` and `llc` for `aarch64` (no newer LLVM is installed on
  gold or the Mac), and on the M4 Pro; search llvm/llvm-project for SLP horizontal-reduction cost reports on loop-carried
  chains (the cost model counts throughput, not the carried latency).
