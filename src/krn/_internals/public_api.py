"""Write and check the public API manifest, `tests/public_api.json`: each public module's names, with the kind of
each and the module that defines it, and the module names reserved for features not built yet.

`write` regenerates the names from the modules and keeps the reserved section. `check` exits 1 when the names are
stale, when a public name is defined under a private package, when a reserved module exists before its owner removed
the reservation, or when a public name uses a reserved prefix. Run it from the workspace as a standalone command:
`mb run --timeout 300 --env krn python krn/krn.py/src/krn/_internals/public_api.py check`.
"""

import importlib
import importlib.util
import inspect
import json
import logging
import sys
from pathlib import Path
from types import ModuleType

import cyclopts

APP = cyclopts.App(name="public_api", help=__doc__.splitlines()[0])
LOG = logging.getLogger(__name__)
MANIFEST = Path(__file__).resolve().parents[3] / "tests" / "public_api.json"
PUBLIC_MODULES = ("krn", "krn.types", "krn.math", "krn.debug", "krn.quantization", "krn.log", "krn.testing")
PRIVATE_PACKAGES = (  # the proposed private packages of #module-internals; a public name is never defined under one
    "krn._internals",
    "krn.compiler",
    "krn.cache",
    "krn.hw",
    "krn.emulator",
    "krn.dispatch",
    "krn.diagnostics",
)
DEFINED_PRIVATE_FOR_NOW = {  # the leaks the check found on 2026-11-13, each with the item that removes it
    "krn.Invariance": "#lang-public-definitions",
    "krn.Reproducibility": "#lang-public-definitions",
    "krn.debug.node": "#lang-debug-module",
    "krn.debug.signature": "#lang-debug-module",
    "krn.debug.value": "#lang-debug-module",
    "krn.quantization.Record": "#lang-public-definitions",
}


def _entry(value: object) -> dict[str, str]:
    kind = "class" if inspect.isclass(value) else "function" if inspect.isroutine(value) else "value"
    return {"kind": kind, "defined_in": getattr(value, "__module__", None) or "data"}


def _names(module: ModuleType) -> dict[str, dict[str, str]]:
    """The names a module exports, each with its kind and defining module: its `__all__`, or else its public names bound
    to something other than a module."""
    if (exported := getattr(module, "__all__", None)) is not None:
        return {name: _entry(getattr(module, name)) for name in sorted(exported)}
    return {
        name: _entry(value)
        for name, value in sorted(vars(module).items())
        if not name.startswith("_") and not isinstance(value, ModuleType)
    }


def _current() -> dict[str, dict[str, dict[str, str]]]:
    return {name: _names(importlib.import_module(name)) for name in PUBLIC_MODULES}


def _load() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _dump(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def _private(defined_in: str) -> bool:
    return any(defined_in == package or defined_in.startswith(f"{package}.") for package in PRIVATE_PACKAGES)


def _problems(manifest: dict, modules: dict[str, dict[str, dict[str, str]]]) -> list[str]:
    """Every way the manifest disagrees with the code, one line each."""
    found = []
    for module, names in modules.items():
        stored = manifest.get("modules", {}).get(module, {})
        if added := sorted(names.keys() - stored.keys()):
            found.append(f"{module} exports {', '.join(added)} that the manifest does not list")
        if removed := sorted(stored.keys() - names.keys()):
            found.append(f"the manifest lists {', '.join(removed)} in {module}, which no longer exports them")
        if changed := sorted(n for n in names.keys() & stored.keys() if names[n] != stored[n]):
            found.append(f"the manifest's kind or definition of {', '.join(changed)} in {module} is stale")
        for name, entry in names.items():
            if _private(entry["defined_in"]) and f"{module}.{name}" not in DEFINED_PRIVATE_FOR_NOW:
                found.append(f"{module}.{name} is defined in {entry['defined_in']}, a private package")
    for leak in DEFINED_PRIVATE_FOR_NOW.keys() - {
        f"{module}.{name}"
        for module, names in modules.items()
        for name, entry in names.items()
        if _private(entry["defined_in"])
    }:
        found.append(f"{leak} is no longer defined under a private package: remove it from DEFINED_PRIVATE_FOR_NOW")
    for module, entry in manifest.get("reserved", {}).items():
        if importlib.util.find_spec(module) is not None:
            found.append(
                f"{module} exists but is reserved for {entry['owner']}: remove its reserved entry in the change "
                "that creates the module"
            )
        prefix = module.removeprefix("krn.") + "_"
        for name in (n for names in modules.values() for n in names if n.startswith(prefix)):
            found.append(f"{name} uses the prefix {prefix!r} that {module} reserves for {entry['owner']}")
    return found


@APP.command
def write() -> None:
    """Regenerate the names of each public module in the manifest, keeping its reserved section."""
    manifest = _load() if MANIFEST.exists() else {}
    manifest["modules"] = _current()
    manifest.setdefault("reserved", {})
    MANIFEST.write_text(_dump(manifest), encoding="utf-8")
    LOG.info("wrote %s: %d modules", MANIFEST, len(PUBLIC_MODULES))


@APP.command
def check() -> None:
    """Exit 1 with one line per problem when the manifest does not match the code."""
    problems = _problems(_load(), _current())
    for problem in problems:
        LOG.error(problem)
    if problems:
        LOG.error("the manifest %s is stale or breaks a reservation: run `write` or fix the reservation", MANIFEST)
        sys.exit(1)
    LOG.info("public API manifest matches %d modules", len(PUBLIC_MODULES))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    APP()
