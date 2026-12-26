import dataclasses
import logging
from dataclasses import is_dataclass
from math import prod

from .._internals.il import format_kernel
from .._internals.launch import il_path
from ..backends import Backend, serving
from ..backends.lowered import Lowered
from ..debug import Artifact, Debug, Inspection
from ..errors import SettingError, TargetError
from ..facts.targets import Target
from ..frontend.geometry import Geometry, Items
from ..runtime.constants import FEW_THREADS
from ..runtime.settings import configure, current_settings, retained
from .dtypes import Dtype
from .ir import Kernel, Node
from .plan import plan

log = logging.getLogger(__name__)


@retained
def emit(kernel: Kernel, target: Target, *, launch: Geometry | None = None) -> str:
    """The text of `lowered`, which is the text a launch compiles: the IL path's where every piece takes the kernel."""
    return lowered(kernel, target, launch=launch).text


@retained
def lowered(kernel: Kernel, target: Target, *, launch: Geometry | None = None) -> Lowered:
    """Lower with the supplied launch geometry, or the default item launch."""
    return _lower(_launched_backend(target), kernel, target, launch)[0]


def _lower(backend: Backend, kernel: Kernel, target: Target, launch: Geometry | None) -> tuple[Lowered, il_path.Trace]:
    geometry = launch if launch is not None else Items(1)
    backend.admit(kernel, target, geometry)
    planned = plan(kernel, geometry, target)
    most_threads = FEW_THREADS if prod(planned.grid) * planned.threads <= FEW_THREADS else 0
    return il_path.lowered(kernel, backend, target, geometry, planned.threads, most_threads=most_threads)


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
    kernel: Kernel,
    target: Target,
    *,
    launch: Geometry | None = None,
    debug: Debug | None = None,
    artifacts: frozenset[Artifact] | None = None,
) -> Inspection:
    """Build the artifacts of `kernel` for `target`: `artifacts` when given, else those `debug.keep` names. The lowering
    runs under `debug`, so the artifacts match a launch under the same settings."""
    settings = debug or current_settings().debug
    backend = _launched_backend(target)
    asked = _asked(settings, backend, artifacts)
    with configure(debug=settings):
        built, trace = _lower(backend, kernel, target, launch)
        inspection = _inspection(kernel, backend, built, asked, settings)
        return dataclasses.replace(
            inspection, source_map=trace.source_map, build_id=built.key, compiler_choices=trace.compiler_choices
        )


def keep_launch(backend: Backend, lowered: Lowered) -> None:
    """Save the artifacts a launch requests through `debug.keep`, from the build the launch compiles: `backend.inspect`
    reads the same memoized build, so the saved PTX and cubin are the ones the launch loads."""
    settings = current_settings().debug
    if settings.keep is not None and not settings.keep:
        return
    _inspection(lowered.kernel, backend, lowered, _asked(settings, backend, None), settings)


def _inspection(
    kernel: Kernel, backend: Backend, lowered: Lowered, asked: frozenset[Artifact], settings: Debug
) -> Inspection:
    """The artifacts `asked` names, each from the lowering of `kernel` and the build `backend` keeps for it, saved to
    `settings.dump_dir` when `settings.keep` names any."""
    captured: dict[Artifact, str | bytes] = {Artifact.IR: format_ir(kernel.body)} if Artifact.IR in asked else {}
    builds = [
        _build(phase.lowered, backend, asked, {Artifact.IR: format_kernel(phase.il)} if Artifact.IR in asked else {})
        for phase in lowered.phases
    ]
    if builds:
        first, _ = builds[0]
        inspection = Inspection(
            kernel.name,
            {**first.artifacts, **captured},
            backend.source_suffix,
            lowered.key[:8],
            tuple(phase for phase, _ in builds),
        )
    else:
        build = _build(lowered, backend, asked, captured)
        inspection, _ = build
        builds.append(build)
    if settings.keep is None or settings.keep:
        log.info("saved %s", ", ".join(map(str, inspection.save(settings.dump_dir))))
    for _, refusal in builds:
        if refusal is not None:
            raise refusal
    return inspection


def _build(
    lowered: Lowered, backend: Backend, asked: frozenset[Artifact], made: dict[Artifact, str | bytes]
) -> tuple[Inspection, TargetError | None]:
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
    return Inspection(lowered.kernel.name, made, backend.source_suffix, lowered.key[:8]), refusal


def _asked(settings: Debug, backend: Backend, artifacts: frozenset[Artifact] | None) -> frozenset[Artifact]:
    """The artifacts to build: those given, else those `debug.keep` names, where `all` is every one the backend makes.
    Nothing named by `debug.keep` means the IR and the text."""
    if artifacts is not None:
        if not artifacts:
            raise SettingError("artifacts", "frozenset()", ", ".join(Artifact))
        variable, asked = "artifacts", artifacts
    else:
        requested = backend.makes if settings.keep is None else settings.keep - {Artifact.STEPS}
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
    if backend.admits(target):
        return
    names = ", ".join(sorted(item.arch for item in backend.targets()))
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
    not admit as a launch does, else the default native one, which `serving` names."""
    if (configured := current_settings().backend) is None:
        return serving(target)
    refuse_unadmitted(configured, target)
    return configured
