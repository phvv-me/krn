"""A project's kbench settings, the `kbench.toml` beside its examples: where they are, the mb environment each language
runs in, and its hosts' device labels and cards. `kbench run` reads it, so no command names an environment, a
PYTHONPATH or a card's UUID by hand."""

import fnmatch
import platform
import shlex
import tomllib
from collections.abc import Mapping
from pathlib import Path

from . import languages
from ._values import value

KBENCH_SOURCE = Path(__file__).resolve().parent.parent  # the folder kbench imports from, put on every PYTHONPATH


@value
class Environment:
    """An mb environment that times some languages.

    pythonpath: folders of the project put on PYTHONPATH, relative to it, after kbench's own source.
    system: the operating system (`platform.system()`) it serves, None for every one."""

    name: str
    languages: tuple[str, ...]
    pythonpath: tuple[str, ...]
    system: str | None

    def script(self, project: Project, arguments: list[str], variables: Mapping[str, str]) -> str:
        """The shell line that runs pytest with `arguments` in `project` inside this environment.

        It runs from the workspace root, and its paths expand from `$PWD`, so the line runs alike on the center and in
        a host's mirror of the workspace. pytest loads no conftest above the examples (`--confcutdir`), so a project
        that keeps them inside its test tree times them without the fixtures and guards of its tests."""
        root = project.root
        paths = [f"$P/{KBENCH_SOURCE.relative_to(Path.cwd())}", *(f"$P/{root / part}" for part in self.pythonpath)]
        settings = [
            *(f"{key}={shlex.quote(setting)}" for key, setting in variables.items()),
            f"PYTHONPATH={':'.join(paths)}",
        ]
        confined = [f"--confcutdir={project.examples.relative_to(root)}", *arguments]
        pytest = f"exec env {' '.join(settings)} python -m pytest {shlex.join(confined)}"
        inner = f"P=$PWD; cd {shlex.quote(str(root))} && {pytest}"
        return f"mb run --env {self.name} sh -c {shlex.quote(inner)}"


@value
class Project:
    """The settings of one project, read from `<root>/kbench.toml`; `root` is relative to the workspace root.

    hosts: each host's `places`, the device labels `--bench-places` keeps, and `device`, the card a job is held to by
    index or UUID; a host the file omits has neither."""

    root: Path
    examples: Path
    runs: Path
    languages: tuple[str, ...]
    environments: tuple[Environment, ...]
    hosts: dict[str, dict[str, str]]

    @classmethod
    def load(cls, root: Path) -> Project:
        """The project at `root`, every language of its environments known to kbench's registry."""
        table = tomllib.loads((root / "kbench.toml").read_text())
        environments = tuple(
            Environment(
                name=name,
                languages=tuple(entry["languages"]),
                pythonpath=tuple(entry.get("pythonpath", ())),
                system=entry.get("system"),
            )
            for name, entry in table["environments"].items()
        )
        for language in {name for env in environments for name in env.languages} | set(table["languages"]):
            languages.get(language)
        return cls(
            root=root,
            examples=root / table["examples"],
            runs=root / table["runs"],
            languages=tuple(table["languages"]),
            environments=environments,
            hosts=table.get("hosts", {}),
        )

    def environment(self, language: str, *, system: str) -> Environment:
        """The environment that times `language` on a machine of `system`."""
        for env in self.environments:
            if language in env.languages and env.system in (None, system):
                return env
        raise ValueError(f"no environment of {self.root / 'kbench.toml'} times {language} on {system}")

    def host(self, name: str | None) -> tuple[str, dict[str, str]]:
        """The name and settings of host `name`, this machine's when None."""
        name = name or platform.node().split(".")[0]
        return name, self.hosts.get(name, {})

    def select(self, name: str) -> list[Path]:
        """The example folders `name` names, relative to the project root.

        A glob (`L1_*`) names every folder it matches; otherwise `name` is a folder's name or the start of exactly
        one."""
        folders = sorted(path.name for path in self.examples.iterdir() if (path / "common.toml").exists())
        if any(mark in name for mark in "*?["):
            matches = fnmatch.filter(folders, name)
        else:
            matches = [folder for folder in folders if folder == name] or [f for f in folders if f.startswith(name)]
            matches = matches if len(matches) == 1 else []
        if not matches:
            raise ValueError(f"{name} names no example, or more than one without a glob")
        return [(self.examples / match).relative_to(self.root) for match in matches]
