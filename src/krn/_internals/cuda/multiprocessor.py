from ..dataclass import value

REGISTER_UNIT = 256  # the registers a warp is given at a time on every card since sm_50 (the CUDA occupancy calculator)


@value
class Multiprocessor:
    """The threads, blocks, 32-bit registers and shared bytes one streaming multiprocessor holds at once.

    `warp` is the warp's width. A block's shared bytes are the linker's static count, which holds the bytes the driver
    keeps for each block (1,088 for a kernel ptxas gives 64 on GH200), and the dynamic bytes of its launch."""

    threads: int
    blocks: int
    registers: int
    shared: int
    warp: int

    def full(self, threads: int, shared: int) -> int:
        """The most blocks of `threads` and `shared` bytes it holds at once, whatever registers they take."""
        return min(self.blocks, self.threads // threads, self.shared // shared if shared else self.blocks)

    def half(self, threads: int, shared: int) -> int:
        """The most blocks of `threads` and `shared` bytes it holds within half its threads, at least one."""
        return max(1, min(self.full(threads, shared), self.threads // 2 // threads))

    def resident(self, threads: int, shared: int, registers: int) -> int:
        """The blocks of `threads` and `shared` bytes it holds at once with `registers` a thread."""
        warps = -(-threads // self.warp)
        held = -(-registers * self.warp // REGISTER_UNIT) * REGISTER_UNIT
        return min(self.full(threads, shared), self.registers // (warps * held))
