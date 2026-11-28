"""What a compilation leaves behind for inspection: the IR as text, the text the serving backend compiles, and the
PTX, cubin and SASS of its build.

`inspect_kernel` builds only the artifacts `KRN_DEBUG_KEEP` names (both the IR and the text when none is named; `all`
is every one the serving backend makes), saves them to `KRN_DEBUG_DUMP_DIR`, and returns an `Inspection` whose
attributes are the artifacts, `inspection.source` for the text. `keep_launch` does the same for a launch under
`KRN_DEBUG_KEEP`, from the build the launch compiles.
"""

import dataclasses
import logging
from dataclasses import is_dataclass

from .._internals.launch import il_path
from ..backends import Backend, serving
from ..backends.lowered import Lowered
from ..debug import Artifact, Debug, Inspection
from ..errors import SettingError, TargetError
from ..facts.targets import Target
from ..frontend.geometry import Items
from ..runtime.settings import configure, current_settings, retained
from .dtypes import Dtype
from .ir import Kernel, Node
from .plan import plan

log = logging.getLogger(__name__)


@retained
def emit(kernel: Kernel, target: Target) -> str:
    """The text of `lowered`, which is the text a launch compiles: the IL path's where every piece takes the kernel."""
    return lowered(kernel, target).text


@retained
def lowered(kernel: Kernel, target: Target) -> Lowered:
    """`kernel` lowered by the backend a launch of `target` runs on, once that backend admits it. No launch is named,
    so the block size is the one an `items` launch gets: the target's default threads per block."""
    backend = _launched_backend(target)
    geometry = Items(1)
    backend.admit(kernel, target, geometry)
    return il_path.lowered(kernel, backend, target, geometry, plan(kernel, geometry, target).threads)[0]


def format_ir[V](value: V, depth: int = 0) -> str:
    """The IR as indented text, one node per line, with the source line of every statement."""
    pad = "  " * depth
    if isinstance(value, tuple):
        return "".join(format_ir(item, depth) for item in value)
    if not (is_dataclass(value) and not isinstance(value, type)):
        return f"{pad}{value}\n"
    fields = [(f.name, getattr(value, f.name)) for f in dataclasses.fields(value) if f.name != "span"]
    scalars = ", ".join(f"{n}={v}" for n, v in fields if isinstance(v, str | int | float | bool | Dtype))
    line = f" (line {value.span.line})" if isinstance(value, Node) else ""
    nested = "".join(format_ir(v, depth + 1) for _, v in fields if not isinstance(v, str | int | float | bool | Dtype))
    return f"{pad}{type(value).__name__} {scalars}{line}\n{nested}"


def inspect_kernel(
    kernel: Kernel, target: Target, *, debug: Debug | None = None, artifacts: frozenset[Artifact] | None = None
) -> Inspection:
    """Build the artifacts of `kernel` for `target`: `artifacts` when given, else those `debug.keep` names. The lowering
    runs under `debug`, so the artifacts match a launch under the same settings. The build is the default block size's
    (`Items(1)`); a launch with another block size compiles its own. Saves them to `debug.dump_dir` when `debug.keep`
    names any."""
    settings = debug or current_settings().debug
    backend = _launched_backend(target)
    asked = _asked(settings, backend, artifacts)
    geometry = Items(1)
    with configure(debug=settings):
        backend.admit(kernel, target, geometry)
        lowered, _ = il_path.lowered(kernel, backend, target, geometry, plan(kernel, geometry, target).threads)
        return _inspection(kernel, backend, lowered, asked, settings)


def keep_launch(backend: Backend, lowered: Lowered) -> None:
    """Save the artifacts a launch under `KRN_DEBUG_KEEP` names, from the build the launch compiles: `backend.inspect`
    reads the same memoized build, so the saved PTX and cubin are the ones the launch loads. Nothing is saved when
    `KRN_DEBUG_KEEP` names nothing."""
    settings = current_settings().debug
    if settings.keep is not None and not settings.keep:
        return
    _inspection(lowered.kernel, backend, lowered, _asked(settings, backend, None), settings)


def _inspection(
    kernel: Kernel, backend: Backend, lowered: Lowered, asked: frozenset[Artifact], settings: Debug
) -> Inspection:
    """The artifacts `asked` names, each from the lowering of `kernel` and the build `backend` keeps for it, saved to
    `settings.dump_dir` when `settings.keep` names any. SASS is built last: its refusal, such as a missing disassembler,
    is raised only after the other artifacts are saved."""
    made: dict[Artifact, str | bytes] = {}
    if Artifact.IR in asked:
        made[Artifact.IR] = format_ir(kernel.body)
    if Artifact.SOURCE in asked:
        made[Artifact.SOURCE] = lowered.text
    deferred = asked & {Artifact.SASS}
    if rest := asked - {Artifact.IR, Artifact.SOURCE} - deferred:
        made.update(backend.inspect(lowered, rest))
    refusal: TargetError | None = None
    if deferred:
        try:
            made.update(backend.inspect(lowered, deferred))
        except TargetError as error:
            refusal = error
    inspection = Inspection(kernel.name, made, backend.source_suffix, lowered.key[:8])
    if settings.keep is None or settings.keep:
        log.info("saved %s", ", ".join(map(str, inspection.save(settings.dump_dir))))
    if refusal is not None:
        raise refusal
    return inspection


def _asked(settings: Debug, backend: Backend, artifacts: frozenset[Artifact] | None) -> frozenset[Artifact]:
    """The artifacts to build: those given, else those `debug.keep` names, where `all` is every one the backend makes.
    Nothing named by `debug.keep` means the IR and the text. An empty set given explicitly asks for nothing, which is
    refused, and so is an artifact the backend does not make, for an inspection and a launch alike."""
    if artifacts is not None:
        if not artifacts:
            raise SettingError("artifacts", "frozenset()", ", ".join(Artifact))
        variable, asked = "artifacts", artifacts
    else:
        requested = backend.makes if settings.keep is None else settings.keep
        variable, asked = "debug.keep", frozenset(requested) or frozenset({Artifact.IR, Artifact.SOURCE})
    if unmade := sorted(asked - backend.makes):
        makes, missing = ", ".join(sorted(backend.makes)), ", ".join(unmade)
        raise SettingError(
            variable,
            missing,
            f"artifacts the {backend.name} backend makes ({makes}), or a backend that makes {missing}",
        )
    return asked


def refuse_unadmitted(backend: Backend, target: Target) -> None:
    """Refuse `target` when the configured `backend` does not admit it, by the backend's name and the targets it admits.
    A launch and an inspection refuse alike, so the artifacts of a configured backend are never another backend's."""
    admitted = backend.targets()
    if target in admitted:
        return
    names = ", ".join(sorted(item.arch for item in admitted))
    cause = backend.unavailable_reason() or "no target of it matches this machine"
    reason = f"it admits {names}" if names else f"it admits no target here, because {cause}"
    raise TargetError(
        f"backend {backend.name!r}",
        target.arch,
        reason,
        "launch on a device of an admitted target, or configure another backend",
    )


def _launched_backend(target: Target) -> Backend:
    """The backend `emit` and `inspect_kernel` build `target` with: the configured one, which refuses a target it does
    not admit as a launch does, else the default native one, which `serving` names. The build memo is process-wide, so
    this instance and the device's share the compile."""
    if (configured := current_settings().backend) is None:
        return serving(target)
    refuse_unadmitted(configured, target)
    return configured
