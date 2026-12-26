# cuda.bindings: the list of a card's processes fails while another process starts

`nvml.device_get_compute_running_processes_v3`, and `cuda.core.system.Device.compute_running_processes` above it, raise
`InsufficientSizeError` when a process opens a context on the card between the call that asks for the number of processes
and the call that fills the list. NVML's own documentation tells the caller to allow for this: "Keep in mind that
information returned by this call is dynamic and the number of elements might change in time. Allocate more space for
infos table in case new compute processes are spawned." The binding hides the size from its caller, so only it can.

Seen 2026-12-25: one case of the leaderboard failed on odin while four sessions shared its RTX 5080.

## Repro

`repro.py` uses only `cuda.bindings`, `cuda.core` and the standard library. It lists the processes of card 0 for 40
seconds while four other processes open and close a context there. Three runs on one machine (RTX 5080, driver
620.70.10, cuda-bindings 13.5.1, cuda-core 1.3.1, Python 3.14.11, x86-64 Linux) failed 27 of 8,597, 29 of 4,446 and 22 of
4,640 calls. `output.txt` holds the end of the second.

Expected: a list, by asking again or with room for more processes than the count.
