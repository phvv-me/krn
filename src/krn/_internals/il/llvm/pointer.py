GLOBAL_SPACE = 1
SHARED_SPACE = 3
CLUSTER_SPACE = 7


class Pointer:
    """`ptr` in the default address space and `ptr addrspace(N)` in any other. Opaque pointers name no pointee, so the
    type of what they point to is written at each load, store and access instead."""

    @classmethod
    def of(cls, space: int = 0) -> str:
        return "ptr" if space == 0 else f"ptr addrspace({space})"
