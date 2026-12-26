from .._internals.dataclass import value

REGISTER_UNIT = 256


@value
class Multiprocessor:
    """The threads, blocks, 32-bit registers and shared bytes that one streaming multiprocessor holds at once.

    `warp` is the warp's width. A block's shared bytes are the linker's static count, which holds the bytes the driver
    keeps for each block (1,088 for a kernel ptxas gives 64 on GH200), and the dynamic bytes of its launch. Its
    registers a thread are the linked kernel's, read from the function and not predicted, and 0 leaves them out."""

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

    def resident(self, threads: int, shared: int = 0, registers: int = 0) -> int:
        """The blocks of `threads` and `shared` bytes it holds at once, set by the budget that runs out first.

        registers: a thread's registers, 0 to leave them out."""
        held = self.full(threads, shared)
        if registers:
            warps = -(-threads // self.warp)
            held = min(held, self.registers // (warps * -(-registers * self.warp // REGISTER_UNIT) * REGISTER_UNIT))
        return held
