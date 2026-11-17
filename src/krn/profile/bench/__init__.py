"""krn's device side of the benchmark harness. The timing protocol and the harness live in kbench, which times every
language through the host this package registers: its device clock (`timers`), its thermal guard (`thermal`) and the
device clock of krn's own launches (`callee.InProcess`)."""
