## [ ] Milestone review {#review-m-foundation-kernels .review}
Refs: 547, 548, 549, 550, 320, 321, 322

**Example replay.** Replay every rung of the matmul ladder, FA1 to FA4 and jagged attention on each owned device, reporting compilation, execution, numerical and refusal outcomes separately, and list each compiled-only and refused cell by name.

**Independent oracles.** Matmul against float64 and attention against a per-document float64 reference, written without krn's code; no kernel is its own oracle.

**Baselines.** Check that each baseline was chosen by the stated rule and that a baseline missing on a card is a named gap.

**Performance acceptance.** Accept a performance receipt only for its device, dtype and shape class after correctness, with the ratio to the baseline and the line count beside it; never claim FA3 or FA4 speed on hardware that did not run them.

**Maintainability rules.** Run the scoped Mainboard rules gate after each feature and the cumulative owner gate before acceptance.
