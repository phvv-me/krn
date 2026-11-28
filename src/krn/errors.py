"""What krn raises and warns with: capture and target errors, kernel errors rebuilt on the host, and the two warnings.

    from krn.errors import CaptureError, TargetError

A `TargetError` is a `CaptureError` that names the feature, the target, why the hardware lacks it and what to do
instead. `PrecisionWarning` and `PerformanceWarning` are `UserWarning`s, so `warnings.filterwarnings` silences or
escalates them.

Arithmetic domain contract (accepted; enforcement is pending in `#checked-arithmetic`). A checked operation that
executes an invalid operation fails its lane at that operation, the first one in the lane, and the launch reports it at
completion. The error class names the cause:

- `OverflowError`: a finite result beyond the range of its dtype. Ordinary rounding (2**24 + 1 in f32) is not overflow.
- `ZeroDivisionError`: division or modulo by zero, including 0 / 0.
- `ValueError`: a real argument outside the function's domain, such as sqrt of a negative or log of zero, and any other
  NaN-producing operation on admitted operands, such as inf - inf, 0 * inf or inf / inf, or a NaN operand to an
  arithmetic or transcendental function. Selecting and sign operations (min, max, copysign, abs, relu, clip),
  float-to-float conversion, the comparisons and the NaN predicates pass a NaN through instead.

Infinity is a valid value until an executed operation is invalid. Inactive masked lanes are not evaluated. Explicit
complex-domain, wider-arithmetic and IEEE-result policies are the only way to change these; each fixes operand and
output types before launch, including any positive-input requirement, and must match the output annotation. Fusion,
reassociation and dead-code elimination keep every observable checked operation and its exception-handler behavior,
and a backend that cannot honor the checks refuses to compile.

Every public exception and warning of krn is defined here, and this module imports nothing from krn but its own
dataclass helpers, so the runtime, the devices and the compiler can all import it without a cycle.
"""

import ast
import linecache
from collections.abc import Sequence
from typing import Self, overload

import numpy as np

from krn._internals.dataclass import node, value

__all__ = [
    "AccessError",
    "BackendUnavailable",
    "CaptureError",
    "CompileFailure",
    "ConstantOverflowError",
    "ConstantShiftError",
    "ConstantValueError",
    "ConstantZeroDivisionError",
    "DeviceError",
    "DeviceLookupError",
    "DiagnosticsLostError",
    "EinError",
    "HardwareError",
    "KernelError",
    "KernelErrorGroup",
    "LaunchOrigin",
    "LayoutError",
    "MethodNotImplemented",
    "OwnershipError",
    "PerformanceWarning",
    "PlacementError",
    "PrecisionWarning",
    "ProbeError",
    "QuarantinedError",
    "SettingError",
    "Span",
    "StaleDeviceError",
    "StreamOwnerError",
    "TargetError",
    "UnalignedArrayError",
    "UnsupportedViewError",
]


class PrecisionWarning(UserWarning):
    """krn reduces numeric precision because the user asked for it at a call site.

    Emitted for approximate `fast.math.*` calls, for reduced-precision matmul accumulation, for float32
    operations a target flushes denormals in (kind `denormal-flush:<operation>`), and later for truncating casts.
    Separate from PerformanceWarning, which reports computed facts.
    Kernel-level warnings go through `performance.warn_once`: once per (kernel, kind, target), keyed by the
    kernel's line and located at the user's line. A fast.math call's kind is its operation (`fast.sqrt`), so
    each approximate operation warns once per kernel and target. Host-side library warnings (matmul reduced
    accumulation, kind `reduced-accumulation`) are once per (operation, kind, target, call site), so each
    line that asks warns once. Silence or escalate with
    `warnings.filterwarnings("ignore" | "error", category=PrecisionWarning)`.
    """


class PerformanceWarning(UserWarning):
    """A computed kernel resource or launch fact exceeds a configurable budget."""


@node
class Span:
    """A position in the user's file; `col` is 1-based like a compiler's."""

    file: str
    line: int
    col: int

    @classmethod
    def of(cls, file: str, node: ast.AST) -> Span:
        line: int = getattr(node, "lineno", 0)
        col: int = getattr(node, "col_offset", 0)
        return cls(file, line, col + 1)

    @classmethod
    def of_method(cls, file: str, call: ast.Call) -> Span:
        """The name of a method call, `map` in `x.map(f)`: a chained step points there, not at the chain's start."""
        assert isinstance(call.func, ast.Attribute)
        return cls.of_attribute(file, call.func)

    @classmethod
    def of_attribute(cls, file: str, attribute: ast.Attribute) -> Span:
        """The name of an attribute, `max` in `x.max[2, 2]()`."""
        assert attribute.end_lineno and attribute.end_col_offset is not None
        return cls(file, attribute.end_lineno, attribute.end_col_offset - len(attribute.attr) + 1)

    def __str__(self) -> str:
        return f"{self.file}:{self.line}:{self.col}"


class CaptureError(Exception):
    """A compiler-style diagnostic: `file:line:col: error: message`, then the source line and a caret."""

    def __init__(self, span: Span | None, message: str) -> None:
        super().__init__(f"{span}: error: {message}" if span else f"error: {message}")
        self.span: Span | None = span
        self.message = message

    def __str__(self) -> str:
        if self.span is None:
            return self.args[0]
        source = linecache.getline(self.span.file, self.span.line).rstrip()
        return f"{self.args[0]}\n    {source}\n    {' ' * (self.span.col - 1)}^" if source else self.args[0]


class UnknownName(CaptureError):
    """A name the kernel's module neither defines nor imports. Capture names the object when the kernel's globals hold
    it, since a kernel reads its names from its own module's text."""

    def __init__(self, span: Span | None, message: str, name: str) -> None:
        super().__init__(span, message)
        self.name = name


class TargetError(CaptureError):
    """An unavailable target feature, with an actionable alternative and an optional source location."""

    def __init__(self, feature: str, target: str, reason: str, instead: str, *, span: Span | None = None) -> None:
        self.feature, self.target, self.reason, self.instead = feature, target, reason, instead
        message = f"{feature} is not available on {target}: {reason.rstrip('.')}. Instead: {instead.rstrip('.')}."
        super().__init__(span, message)


_LOG_KEPT = 8 * 1024  # the bytes of a toolchain log kept at each end; the middle is cut and its size reported


def _bounded_log(text: str) -> tuple[str, int]:
    """The toolchain log `text` bounded to its first and last `_LOG_KEPT` bytes, with a line that says how many bytes
    between them were cut, and that count. A log within both bounds is returned whole, with a cut of 0."""
    raw = text.encode()
    if len(raw) <= 2 * _LOG_KEPT:
        return text, 0
    cut = len(raw) - 2 * _LOG_KEPT
    head, tail = raw[:_LOG_KEPT].decode(errors="replace"), raw[-_LOG_KEPT:].decode(errors="replace")
    return f"{head}\n... {cut} bytes of the log cut ...\n{tail}", cut


def first_message(log: str) -> str:
    """The message on the first line of a toolchain log, after its last `error: `, so that the tool's path does not
    lead the reason."""
    line = log.splitlines()[0] if log else "no output"
    return line.rsplit("error: ", 1)[-1] if "error: " in line else line


class CompileFailure(CaptureError):
    """A toolchain refused to build a kernel that capture accepted: the kernel and the target, the toolchain's first
    message as the reason, and `log`, its whole output bounded by `_bounded_log`, with `cut` the bytes removed from it.
    The message names the reason and the instead; the log carries the rest."""

    def __init__(self, feature: str, target: str, reason: str, instead: str, log: str) -> None:
        self.feature, self.target, self.reason, self.instead = feature, target, reason, instead
        self.log, self.cut = _bounded_log(log)
        message = f"{feature} failed to build on {target}: {reason.rstrip('.')}. Instead: {instead.rstrip('.')}."
        super().__init__(None, message)


class ConstantOverflowError(CaptureError, OverflowError):
    """A capture-time constant outside its type: a literal that does not fit, or a constant result that does not."""


class ConstantZeroDivisionError(CaptureError, ZeroDivisionError):
    """A capture-time division or modulo by a constant zero."""


class ConstantShiftError(CaptureError, ValueError):
    """A capture-time shift by a negative count."""


class ConstantValueError(CaptureError, ValueError):
    """A capture-time conversion of NaN to an integer, which has no integer value."""


class MethodNotImplemented(CaptureError, NotImplementedError):
    """A version of a function, named with `method=`, that the type of the operand has no path for on the target."""


class FormNotImplemented(CaptureError, NotImplementedError):
    """A form of the language that the compiler does not build yet. It is planned, and the message names it."""


class SettingError(ValueError):
    """An override cannot be interpreted as the setting it names."""

    def __init__(self, variable: str, value: str, expected: str) -> None:
        super().__init__(f"{variable}={value!r}: expected {expected}")


class EinError(ValueError):
    """An `ein` expression krn does not run, or operands that do not fit it. The message names the input, the form
    expected and the way out."""


class LayoutError(ValueError):
    """A layout refusal: an array's strides, alignment or extents do not meet what the kernel declares, or what a view
    operation or a bulk copy needs. The message names the argument, its layout and the copy or view that fixes it."""


class UnsupportedViewError(LayoutError):
    """An array view krn cannot execute yet: its memory is not C-contiguous, as a transpose, a Fortran order or a
    strided slice is. The message names the strides, the reason and the copy that makes the array contiguous."""

    def __init__(self, array: np.ndarray) -> None:
        super().__init__(
            f"a view of shape {array.shape} with strides {array.strides} is not C-contiguous, and krn executes only "
            "C-contiguous memory for now; pass an explicit copy, np.ascontiguousarray(array), which keeps the values "
            "and their logical order"
        )


def require_c_contiguous(array: np.ndarray) -> None:
    """Refuse a view before any memory is wrapped or copied, so the caller sees the copy it must make."""
    if not array.flags.c_contiguous:
        raise UnsupportedViewError(array)


class UnalignedArrayError(LayoutError):
    """An array or view whose elements do not start on their natural boundary, so krn cannot read them as elements. The
    compiler never copies it; the message names the copy the caller makes."""


def require_aligned(array: np.ndarray) -> None:
    """Refuse an array whose elements are misaligned before it is wrapped or passed to a kernel."""
    if not array.flags.aligned:
        raise UnalignedArrayError(
            f"an array of {array.dtype} with address {array.ctypes.data} and strides {array.strides} is not aligned to "
            f"its {array.itemsize}-byte elements, so krn cannot read its elements; krn never copies silently, so copy "
            "it yourself: np.array(array) allocates storage aligned for its dtype"
        )


class HardwareError(RuntimeError):
    """Unavailable hardware, with an actionable hint."""

    def __init__(self, message: str, fix: str) -> None:
        self.fix = fix
        super().__init__(f"{message}. {fix}")


class ProbeError(HardwareError):
    """A native source could not be loaded or queried."""


class DeviceError(HardwareError):
    """A device session could not satisfy a request."""


class DeviceLookupError(DeviceError, LookupError):
    """No device of the session matches the selector."""


class PlacementError(DeviceError):
    """A launch cannot be placed on one device with the memory it touches."""


class AccessError(DeviceError):
    """A launch would read argument memory that another device owns, and no verified peer-access contract admits it."""


class OwnershipError(DeviceError):
    """An array's owning device cannot be found from what its exporter says, so no device can be inferred from it."""


class StaleDeviceError(DeviceError):
    """A device of an older discovery generation was used after rediscovery replaced its session."""


class StreamOwnerError(DeviceError, TypeError):
    """A stream was used for work of a device other than the one that created it."""


class BackendUnavailable(RuntimeError):
    """The entry's vendor has no krn backend, or its backend module cannot load on this machine."""


class QuarantinedError(RuntimeError):
    """A launch refused because its stream saw a device fault; the fault is the cause."""


LAUNCHED = "launched at "


INFERRED = "inferred from the arguments"


@value
class LaunchOrigin:
    """Where a kernel was launched: its name, the target it ran on, the source line of the launch when known, and the
    geometry it asked for as written (`Blocks(x=1, ...)`), or INFERRED when the arguments chose it."""

    kernel: str
    target: str
    file: str | None
    line: int | None
    geometry: str = INFERRED

    def note(self) -> str:
        """The note a delivered failure carries, naming the launch site."""
        where = "an unknown line" if self.file is None else f"{self.file}:{self.line}"
        return f"{LAUNCHED}{where} (kernel {self.kernel} on {self.target})"


class DiagnosticsLostError(Exception):
    """Failures the device counted but did not retain. lost is None when their number is unknown."""

    def __init__(self, lost: int | None, *, capacity: int, reason: str) -> None:
        self.lost = lost
        self.capacity = capacity
        super().__init__(
            f"{lost} more failures were not recorded (errors.capacity={capacity})"
            if lost is not None
            else f"the number of failures is unknown: {reason}"
        )


class KernelErrorGroup(ExceptionGroup):
    """The failures of one kernel launch: each distinct failure once, with the occurrences it stands for.

    multiplicities is parallel to exceptions. A DiagnosticsLostError member stands for `lost` failures, None when their
    number is unknown: its entry is 1, and total_observed counts `lost` in its place. total_observed counts every
    occurrence the group accounts for. unclassified is the loss member's count: failures whose payloads were not
    retained, which no predicate over the retained members places. A subset that omits members of a group with
    unclassified failures may be missing some of them, so it is never exact, and neither is a group whose loss is
    unknown; then total_observed is only a bound.
    """

    def __new__(
        cls,
        kernel: str,
        exceptions: Sequence[Exception],
        multiplicities: Sequence[int],
        *,
        origin: LaunchOrigin | None = None,
    ) -> Self:
        return super().__new__(cls, kernel, exceptions)

    def __init__(
        self,
        kernel: str,
        exceptions: Sequence[Exception],
        multiplicities: Sequence[int],
        *,
        origin: LaunchOrigin | None = None,
    ) -> None:
        if len(exceptions) != len(multiplicities):
            raise ValueError("a multiplicity is given for each exception of the group")
        super().__init__(kernel, exceptions)
        losses = [error for error in self.exceptions if isinstance(error, DiagnosticsLostError)]
        if len(losses) > 1:
            raise ValueError("a group holds at most one DiagnosticsLostError")
        self.kernel = kernel
        self.origin = origin
        self.multiplicities = tuple(multiplicities)
        self._multiplicity = {
            id(error): count for error, count in zip(self.exceptions, self.multiplicities, strict=True)
        }
        self.lost: int | None = losses[0].lost if losses else 0
        self._bounded = False
        counted = sum(
            count
            for error, count in zip(self.exceptions, self.multiplicities, strict=True)
            if not isinstance(error, DiagnosticsLostError)
        )
        self.total_observed = counted + (self.lost or 0)

    @property
    def unclassified(self) -> int | None:
        """The failures of the loss member, None when their number is unknown; 0 when there is no loss member."""
        return self.lost

    @property
    def exact(self) -> bool:
        """Whether total_observed is a count: the loss, if any, is known and no unclassified failure was left out."""
        return self.lost is not None and not self._bounded

    @overload
    def derive[E: Exception](self, excs: Sequence[E], /) -> ExceptionGroup[E]: ...

    @overload
    def derive[E: BaseException](self, excs: Sequence[E], /) -> BaseExceptionGroup[E]: ...

    def derive(self, excs: Sequence[BaseException], /) -> BaseExceptionGroup[BaseException]:
        """The group of these members of this group, each keeping its multiplicity; a foreign exception is refused.

        A subset that leaves out members of a group with unclassified failures is bounded, unless it holds only the loss
        member, which states its own count.
        """
        try:
            multiplicities = [self._multiplicity[id(error)] for error in excs]
        except KeyError as foreign:
            raise ValueError("a derived group takes only members of the group it derives from") from foreign
        members = [error for error in excs if isinstance(error, Exception)]
        derived = type(self)(self.kernel, members, multiplicities, origin=self.origin)
        leaves_out = len(excs) < len(self.exceptions)
        only_loss = all(isinstance(error, DiagnosticsLostError) for error in excs)
        derived._bounded = self._bounded or (leaves_out and self.unclassified != 0 and not only_loss)
        return derived


class KernelError(RuntimeError):
    """An error the host could not rebuild as the class the kernel raised.

    The message names the class and its arguments. kernel, site (file and line), class_name, block, thread and item say
    where it was raised. __cause__ is the failure that prevented the rebuild, when there was one.
    """

    def __init__(
        self,
        message: str,
        *,
        kernel: str,
        site: tuple[str, int],
        class_name: str,
        block: int,
        thread: int,
        item: int | None,
    ) -> None:
        super().__init__(message)
        self.kernel = kernel
        self.site = site
        self.class_name = class_name
        self.block = block
        self.thread = thread
        self.item = item
