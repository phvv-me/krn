"""Annotations read as values: the one place krn reads a signature or a class's annotations.

Python 3.14 defers every annotation (PEP 649), so a name defined later in a module, or one imported only under
`TYPE_CHECKING`, has no value yet when the annotation is written. `signature` and `hints` read with FORWARDREF: a name
that resolves now is its value, and one that does not stays a `ForwardRef` instead of raising. `evaluated` resolves a
`ForwardRef` that a dataclass captured when its class was built, or a string an author quoted, in the module that
defines it, so a name defined after a configuration struct is found when the struct is read.
"""

import inspect
from annotationlib import Format, ForwardRef, get_annotations
from collections.abc import Callable, Hashable
from types import GenericAlias, ModuleType, UnionType
from typing import Annotated, get_args, get_origin

type Annotation = type | GenericAlias | UnionType | str | ForwardRef


def signature[R](function: Callable[..., R]) -> inspect.Signature:
    """The signature of `function`, read with FORWARDREF: a name that does not resolve stays a `ForwardRef`."""
    return inspect.signature(function, annotation_format=Format.FORWARDREF)


def hints(klass: type) -> dict[str, Annotation]:
    """The annotations `klass` declares itself, read with FORWARDREF. A base class's annotations are its own to read."""
    return get_annotations(klass, format=Format.FORWARDREF)


def evaluated(annotation: Annotation, module: ModuleType) -> Annotation:
    """The annotation with its deferred names resolved in `module` now: a string is evaluated there, and a `ForwardRef`
    is evaluated again, since a name defined after it was captured may exist by now. A value passes through, and a name
    still undefined stays a `ForwardRef`."""
    ref = ForwardRef(annotation) if isinstance(annotation, str) else annotation
    if isinstance(ref, ForwardRef):
        return ref.evaluate(globals=vars(module), format=Format.FORWARDREF)
    return ref


def annotated(annotation: Annotation, module: ModuleType) -> Annotation:
    """`evaluated`, except that an `Annotated` annotation whose metadata fails is evaluated again as Python does, so
    the error reaches the caller. FORWARDREF keeps such a failure as a ForwardRef, which would drop its metadata."""
    value = evaluated(annotation, module)
    if isinstance(value, ForwardRef) and "Annotated[" in value.__forward_arg__:
        return value.evaluate(globals=vars(module), format=Format.VALUE)
    return value


def parts(annotation: Annotation) -> tuple[Annotation, tuple[Hashable, ...]]:
    """The type an annotation declares and the metadata `Annotated` attaches to it: `Annotated[T, m]` gives `T` and
    `(m,)`, and any other annotation gives itself with no metadata."""
    if get_origin(annotation) is Annotated:
        base, *metadata = get_args(annotation)
        return base, tuple(metadata)
    return annotation, ()
