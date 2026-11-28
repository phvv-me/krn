from typing import NoReturn


def intercepted_by_capture(name: str) -> NoReturn:
    """The body of a declaration that the kernel compiler lowers at its call: the host never runs it, so the call that
    reaches it outside a kernel is refused by name and says where it belongs."""
    raise NotImplementedError(f"{name} is lowered by the kernel compiler at its call: call it in a @kernel function")


def native_only(name: str) -> NoReturn:
    """The body of an operation with no host or portable form: a target lowers it natively, and the host refuses it by
    name and points at the target docs and `explain()`."""
    raise NotImplementedError(
        f"{name} has no host or portable form: only a target that lowers it natively runs it; see the target docs "
        f"and explain({name}) for the targets that do"
    )
