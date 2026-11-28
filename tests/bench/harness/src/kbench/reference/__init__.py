"""Reference code beside a benchmark folder, and the numbers that compare it with krn's own, at two levels.

The compiler level is LLVM-family text: the AIR that krn prints for an Apple GPU against the AIR of the best open route
(MLX ships one metallib, which `metal-objdump` disassembles), both read after the same optimizer, and the NVVM IR krn
prints for a card. The device level is the machine code that ran: the SASS of any CUDA route's cubin, vendor libraries
included. A reference is one kernel variant, so its file names the route and the target, and its header says what it
was read from. `Fingerprint` reduces either level to the counts that decide a kernel's speed, so a listing is read only
where two fingerprints differ.

    python -m kbench.reference mlx FOLDER LIBRARY FUNCTION...   the AIR of MLX kernels into FOLDER/reference
    python -m kbench.reference krn FOLDER KEPT                  krn's kept text (KRN_DEBUG_DIR) likewise
    python -m kbench.reference compare FOLDER                   the fingerprints of FOLDER/reference
"""

from .fingerprint import Fingerprint as Fingerprint
