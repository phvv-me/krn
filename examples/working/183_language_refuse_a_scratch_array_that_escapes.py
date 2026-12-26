"""A kernel returns only the arrays it allocates, so block-shared and register scratch cannot escape a launch

`empty_like` makes the one output array of a launch, and the launch returns it, filled, on every device. Two kinds of
scratch cannot be returned: a block-shared array, which the block uses across its barrier, and a register tile, which
lives in one lane. Each returned name is refused at capture, before any device work, with the reason: the shared array
does not outlive the launch, and the register tile lives on chip and does not outlive the launch either. A type checker
refuses the returned register tile as well, so the example holds the two kernels as text (`krn.debug.from_text`).

Milestone: 1
Topics: returned arrays, allocation once per launch, shared memory, registers, escape refusals
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import debug, empty_like, items, kernel
from krn import types as T
from krn.errors import CaptureError

REFUSED = debug.from_text(
    """
    from krn import kernel, shared_array, zeros
    from krn import types as T


    @kernel
    def returns_shared(x: T.vf32) -> T.vf32:
        scratch = shared_array(T.f32, 8)
        return scratch


    @kernel
    def returns_register(x: T.vf32) -> T.vf32:
        lane = zeros(T.f32, 4)
        return lane
    """,
    "refused_scratch_returns",
)

log = logging.getLogger("183_language_refuse_a_scratch_array_that_escapes")


@kernel
def scaled(x: T.vf32) -> T.vf32:
    out = empty_like(x)
    for i in items(x):
        out[i] = x[i] * 3
    return out


def main() -> None:
    source = np.arange(1003, dtype=np.float32)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            np.testing.assert_array_equal(scaled(krn.tensor(source)).numpy(), source * 3)
            log.info("%s one output allocation per launch: 1003 floats, agrees with numpy", level)

    for label, scratch_kernel in (("shared", REFUSED.returns_shared), ("register", REFUSED.returns_register)):
        try:
            scratch_kernel(np.zeros(8, np.float32))
        except CaptureError as error:
            assert "does not outlive the launch" in str(error), str(error)
            log.info("[capture] a returned %s array is refused before launch: %s", label, str(error).splitlines()[0])
        else:
            raise AssertionError(f"a returned {label} array escaped the launch")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
