# Borrowed views

A view of a launch tensor (`x[i]`, `x[i, :]`, `x.T`) names memory the caller owns. The kernel neither allocates nor frees
it. The one exception is a returned array, which the host allocates once per launch and the body fills
(`krn/compiler/ir.py`, `Handle`). This page states the rules that the code already fixes and the points still open.

## Fixed now

- Aliasing: when the compiler cannot prove two writable arguments disjoint, it records `unproven_aliasing`
  (`krn/compiler/performance.py`) and warns with `cannot prove writable arguments disjoint`. This is a warning, not a
  refusal, and it is the state that must change.
- Lifetime across a launch: a captured tensor, one a local function reaches without an argument, lives exactly as long
  as the launch (`krn/compiler/ir.py`, `Capture`).
- DLPack: `from_dlpack` refuses until the ownership and stream contract is built (`krn/frontend/memory.py`). The buffer
  bridge never assumes a no-copy handoff (`krn/devices/bridge.py`).

## Open

- Writable overlap must become a refusal that names both arguments. The refusal point is decided
  (`#lang-decision-overlap`, 2026-11-05): a launch in which a written argument overlaps another is rejected with a
  `TypeError` naming both, and a read-only buffer is rejected for a written argument. The check is `check_aliases` in
  `runtime/validate.py`, owned by `#api-views`; until it lands the warning stands.
- Async completion of a launch, and what a view means while its launch is still running: owned by `#launch-1`.
- DLPack lifetime: the consumer does not exist yet. Its rule is verified only when `from_dlpack` is built on the M5
  ownership and stream contract; the CPU exporter in the krn env (numpy) can check the CPU leg then.
