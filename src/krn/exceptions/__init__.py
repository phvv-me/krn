"""Python exceptions a kernel raises and catches, and how the host rebuilds them.

The contract. A kernel raises and catches only the builtins ADMITTED names (Exception, ArithmeticError,
FloatingPointError, OverflowError, ZeroDivisionError, AssertionError, AttributeError, LookupError, IndexError, KeyError,
ValueError, TypeError, RuntimeError, NotImplementedError) and user classes whose construction path device_safe accepts
and whose builtin base is admitted. Every other builtin is refused with its REFUSED category: host control flow,
interpreter state, host resources or text. A raise passes positional arguments only, under PAYLOAD_RULE. Host
BaseException control flow and the construction of exception groups are separate capabilities this list does not imply.
Never admitted in M1: except*, bare except:, except BaseException, the construction of an exception group, and a
coordinated exit; a raise that can end some lanes of a block before a barrier is refused with EXIT_REFUSAL.

Accepted decisions. A launch that observes one failure raises it bare; two or more observations, even at one site, are
raised as a counted KernelErrorGroup, which counts occurrences rather than sites.
Prior writes stay, and the arrays a launch returns are invalid after an uncaught failure. try, except, else, rethrow and
finally are admitted together, and any other form is rejected by name. A caught error resumes its lane through the
handler; an uncaught one fails the launch when it is awaited or synchronized, and unsafe barrier participation is
refused.

Design. A failing lane writes one bounded record (class, site, logical item, payload words, optional cause) and ends.
The launch's buffer is a 16-byte header and `capacity` records, claimed by 32-bit atomics; a claim past the capacity
stores nothing and the count is the only evidence. The host reads the buffer only after the launch completed.

Safe completion, as krn.runtime.completion states it: a failing lane ends after writing its record and is never trapped;
the host reads a launch's error buffer only after that launch's completion event, and the launch's arguments and the
buffer stay retained until then; a fault reported at completion is delivered as that fault, never as a kernel failure;
a lane ends early only where the barrier rules admit it.
"""

from ..errors import DiagnosticsLostError, KernelError, KernelErrorGroup, LaunchOrigin
from .counts import FailureCounts
from .device_safe import Reason, device_safe
from .group import Member
from .host import rebuild
from .program import ExpectedLaunches, PendingLaunch, ProgramErrors, settle_all
from .records import ErrorBuffer, ErrorEvent, decode_error, encode_error
from .sites import ArgTag, ErrorSiteTable, RaiseSite
from .table import ClassChangedError, ErrorClassTable

__all__ = [
    "ArgTag",
    "ClassChangedError",
    "DiagnosticsLostError",
    "ErrorBuffer",
    "ErrorClassTable",
    "ErrorEvent",
    "ErrorSiteTable",
    "ExpectedLaunches",
    "FailureCounts",
    "KernelError",
    "KernelErrorGroup",
    "LaunchOrigin",
    "Member",
    "PendingLaunch",
    "ProgramErrors",
    "RaiseSite",
    "Reason",
    "decode_error",
    "device_safe",
    "encode_error",
    "rebuild",
    "settle_all",
]
