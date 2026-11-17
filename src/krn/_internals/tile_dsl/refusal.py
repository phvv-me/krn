"""The explained refusals of a tile DSL translator: a thread-level construct points at cuda-python, which runs it, and a
construct the translator does not print yet names the item that adds it. A translator subclasses `Refusal` with its
target name and reasons, and its own refusals beside them."""

from typing import ClassVar

from krn.compiler.ir import Expr, Intrinsic, Stmt
from krn.errors import Span, TargetError

CUDA_PYTHON_INSTEAD = 'run the kernel with krn.configure(backend="cuda-python")'


class TileRefusal:
    """Builds the `TargetError` of a construct a translator refuses, named by its node type."""

    target: ClassVar[str]
    thread_reason: ClassVar[str]
    thread_instead: ClassVar[str] = CUDA_PYTHON_INSTEAD
    open_reason: ClassVar[str]
    open_instead: ClassVar[str] = f"{CUDA_PYTHON_INSTEAD} until that item lands"

    @classmethod
    def thread_level(cls, step: Stmt | Expr) -> TargetError:
        return cls.thread_feature(feature_of(step), step.span)

    @classmethod
    def thread_feature(cls, feature: str, span: Span | None) -> TargetError:
        return TargetError(feature, cls.target, cls.thread_reason, cls.thread_instead, span=span)

    @classmethod
    def open(cls, step: Stmt | Expr) -> TargetError:
        return cls.unsupported(feature_of(step), step.span)

    @classmethod
    def unsupported(cls, feature: str, span: Span | None) -> TargetError:
        return TargetError(feature, cls.target, cls.open_reason, cls.open_instead, span=span)


def feature_of(step: Stmt | Expr) -> str:
    """The name a refusal gives a construct: its intrinsic's name, or its node type."""
    if isinstance(step, Intrinsic):
        return f"the {step.name} intrinsic"
    kind = "expression" if isinstance(step, Expr) else "statement"
    return f"the {type(step).__name__} {kind}"
