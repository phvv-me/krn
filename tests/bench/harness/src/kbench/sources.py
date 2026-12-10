"""The sources shared by a benchmark entry, its input generator and its oracle."""

import ast
import hashlib
import os
import tomllib
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=256)
def _imports(data: bytes) -> tuple[tuple[str, int], ...]:
    names = set()
    try:
        tree = ast.parse(data)
    except SyntaxError:
        return ()  # the collector reports invalid source when this language is selected
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update((item.name, 0) for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names.add((base, node.level))
            names.update((".".join(filter(None, (base, item.name))), node.level) for item in node.names)
    return tuple(sorted(names))


def _helpers(path: Path, data: bytes, bench: Path) -> set[Path]:
    """Resolve the suite's package imports and the short helper names added to sys.path by its conftest."""
    paths = set()
    for name, level in _imports(data):
        if level > len(path.parents):
            continue
        if level:
            bases = [path.parents[level - 1]]
        elif name.startswith("tests.bench."):
            bases = [bench]
            name = name.removeprefix("tests.bench.")
        else:
            bases = [bench / "common/py", path.parent]
        if not name:
            continue
        for base in bases:
            module = base.joinpath(*name.split("."))
            for candidate in (module.with_suffix(".py"), module / "__init__.py"):
                if candidate.is_relative_to(bench) and candidate.is_file():
                    paths.add(candidate)
    return paths


def version_source(version: Path) -> tuple[str, str]:
    """Hash the entry for token joins, and its workload for replay. Paths are relative to the case on every host."""
    version = version.resolve()
    folder = version.parent
    bench = folder.parent
    manifest = folder / "common.toml"
    manifest_data = manifest.read_bytes()
    fields = tomllib.loads(manifest_data.decode())
    files = {manifest: manifest_data}
    pending = {version}
    if (reference := folder / "common.py").is_file():
        pending.add(reference)
    while pending:
        path = pending.pop()
        data = path.read_bytes()
        files[path] = data
        if path.suffix == ".py":
            pending.update(_helpers(path, data, bench) - files.keys())
    if version.suffix in {".jl", ".mojo"}:
        for path in (bench / "common" / version.suffix[1:]).glob(f"*{version.suffix}"):
            files[path] = path.read_bytes()
    for pattern in fields.get("sources", {}).get(version.name, ()):
        matches = sorted(folder.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"{manifest}: {version.name} source pattern {pattern!r} matched no files")
        for path in matches:
            files[path.resolve()] = path.read_bytes()
    digest = hashlib.sha256(b"kbench-workload-v1\0")
    contents = {Path(os.path.relpath(path, folder)).as_posix(): data for path, data in files.items()}
    for name, data in sorted(contents.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return hashlib.sha256(files[version]).hexdigest(), digest.hexdigest()
