"""Repeated runs of one kernel launch, reported apart by how each repeat was made.

`run_intra` repeats the call in this interpreter, where the program compiled once stays in memory. `run_fresh_process`
starts a new interpreter per repeat that loads the artifact the first one stored. `run_fresh_compilation` starts a new
interpreter per repeat with an empty cache, so the kernel is built again. `summarize` reads the outputs of one kind.
A spec `module:function` names a zero-argument callable that builds the device, compiles, launches, synchronizes and
returns the output as a host array, so every repeat runs the same envelope.
"""
