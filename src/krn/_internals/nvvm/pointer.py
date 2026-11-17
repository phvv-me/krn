"""The spelling of an LLVM pointer in the opaque-pointer grammar that libNVVM 13.5 compiles (trial 135, 2026-11-06)."""


def bare(typed: str) -> str:
    """The value name of a typed operand such as `ptr addrspace(3) %t.4`."""
    return typed.rsplit(" ", 1)[-1]


class Pointer:
    """`ptr` in the default address space and `ptr addrspace(N)` in any other. Opaque pointers name no pointee, so the
    type of what they point to is written at each load, store and access instead."""

    @classmethod
    def of(cls, space: int = 0) -> str:
        return "ptr" if space == 0 else f"ptr addrspace({space})"
