"""Write the release spec of krn: its API, callouts, examples and milestones, as one JSON file.

Run `mb run --env krn krn-spec` from the workspace root, or `mb run --env krn python -m krn._internals.spec.build`. The
file `krn-spec-<version>.json` goes to `--out`, which defaults to `KRN_SPEC_OUT` and then to the site's `data/spec`. The
API is read statically with griffe, so no module is imported for its docstrings, and the milestones are the folders of
the roadmap. `--check` fails when the file in `--out` is not what the builder writes.
"""

import ast
import json
import logging
import os
import platform
import re
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, replace
from datetime import date
from graphlib import CycleError, TopologicalSorter
from operator import attrgetter
from pathlib import Path
from typing import Annotated

import cyclopts
import griffe

from krn._internals.dataclass import value
from krn._internals.spec.notebook import Json
from krn._internals.spec.notebook import read as read_notebook

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "src"
EXAMPLES = ROOT / "examples"
ROADMAP = ROOT / "roadmap"
SCHEMA_ID = "krn.spec"
SCHEMA_VERSION = 6
SCHEMA_FILE = Path(__file__).with_name("schema.json")
MILESTONE = re.compile(r"^# \[[ ~!x]\] (?P<title>.+?) \{#[^\s}]+\}$")
UNCOMMITTED = "uncommitted"
DEFAULT_OUT = Path(os.environ.get("KRN_SPEC_OUT", ROOT / "../krn.dev/data/spec")).resolve()
DOCUMENTED_MODULES = ("krn.math", "krn.fast.math", "krn.lang.nv", "krn.errors")
FORMS = ("Unary", "Binary")  # the operation forms of krn._internals.forms, whose `__call__` overloads state the calls
NO_NEEDS = "none"
DEPRECATED_CALLS = {"warnings.deprecated", "deprecated"}
MARKER = "Supported on (generated):"
DIRECTIVE = re.compile(r"^(\s*)\.\. (versionadded|versionchanged|deprecated)::(.*)$")
VERSION = re.compile(r"\d+(\.\d+)+")
VENDOR_LINE = re.compile(r"^(?P<vendor>NVIDIA|Apple|AMD|CPU): (?P<runs>.*)$")
REQUIREMENT = re.compile(r"^(?P<vendor>\w+) from (?P<target>\S+): (?P<text>.+)$")
LOG = logging.getLogger(__name__)
APP = cyclopts.App(name="build", help=__doc__.splitlines()[0])


class SpecError(ValueError):
    """A docstring or decorator that breaks the spec's rules. The build stops and names the object."""


@value
class Callout:
    """A `.. versionadded::`, `.. versionchanged::` or `.. deprecated::` directive of a docstring."""

    kind: str
    version: str
    text: str


@value
class DocParameter:
    name: str
    annotation: str | None
    description: str


@value
class DocRaise:
    exception: str
    description: str


@value
class Doc:
    """The prose of a docstring: its summary paragraph, the rest of its text and the Google sections."""

    summary: str
    description: str
    parameters: tuple[DocParameter, ...] = ()
    returns: str | None = None
    raises: tuple[DocRaise, ...] = ()
    examples: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@value
class Run:
    """One run of targets in a vendor row, as `sm_80+` and what the targets do there."""

    targets: str
    reading: str


@value
class VendorRow:
    vendor: str
    runs: tuple[Run, ...]


@value
class Requirement:
    vendor: str
    target: str
    text: str


@value
class Supported:
    """The generated "Supported on" block: one reading for every target, or a row per vendor, and the requirements."""

    everywhere: str | None = None
    vendors: tuple[VendorRow, ...] = ()
    requires: tuple[Requirement, ...] = ()


@value
class Argument:
    name: str
    kind: str
    annotation: str | None
    default: str | None


@value
class Signature:
    parameters: tuple[Argument, ...]
    returns: str | None


def read_docstring(owner: str, text: str) -> tuple[Doc, tuple[Callout, ...], Supported | None]:
    """The prose, the callouts and the generated block of one docstring. `owner` names the object in errors."""
    lines, callouts, support = _split(owner, text.splitlines())
    sections = griffe.Docstring("\n".join(lines).strip()).parse("google")
    return _doc(owner, sections), tuple(callouts), _supported(owner, support)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _body_end(lines: list[str], start: int, indent: int | None) -> int:
    """The index after the non-blank lines under line `start`, which must be indented past `indent` when it is given."""
    end = start + 1
    while end < len(lines) and lines[end].strip() and (indent is None or _indent(lines[end]) > indent):
        end += 1
    return end


def _split(owner: str, lines: list[str]) -> tuple[list[str], list[Callout], list[str]]:
    """The lines that are prose, the callouts, and the lines of the generated block, each in the order they appear."""
    prose: list[str] = []
    callouts: list[Callout] = []
    support: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if match := DIRECTIVE.match(line):
            end = _body_end(lines, index, _indent(line))
            callouts.append(_callout(owner, match, lines[index + 1 : end]))
            index = end
        elif line.strip() == MARKER:
            end = _body_end(lines, index, None)
            support.extend(lines[index + 1 : end])
            index = end
        else:
            prose.append(line)
            index += 1
    return prose, callouts, support


def _callout(owner: str, match: re.Match[str], body: list[str]) -> Callout:
    kind, version = match.group(2), match.group(3).strip()
    if not VERSION.fullmatch(version):
        raise SpecError(f"{owner}: `.. {kind}::` needs a dotted version, got {version!r}")
    return Callout(kind=kind, version=version, text=" ".join(line.strip() for line in body))


def _split_top(text: str) -> list[str]:
    """The `; `-separated parts of a line, not counting the separators inside brackets."""
    parts: list[str] = []
    depth = start = 0
    for index, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if char == ";" and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    return [*parts, text[start:].strip()]


def _supported(owner: str, lines: list[str]) -> Supported | None:
    """The generated block: a vendor line starts a row, a `Requires:` line starts the requirements, and any other line
    continues the row or the requirements above it."""
    if not lines:
        return None
    rows: list[str] = []
    for line in (line.strip() for line in lines):
        if line.startswith("Requires: ") or VENDOR_LINE.match(line) or line.endswith(" on every target") or not rows:
            rows.append(line)
        else:
            rows[-1] += f" {line}"
    everywhere = None
    vendors: list[VendorRow] = []
    requires: tuple[Requirement, ...] = ()
    for row in rows:
        if match := VENDOR_LINE.match(row):
            runs = (
                Run(targets=part.split(" ", 1)[0], reading=part.partition(" ")[2]) for part in _split_top(match["runs"])
            )
            vendors.append(VendorRow(vendor=match["vendor"], runs=tuple(runs)))
        elif row.startswith("Requires: "):
            requires = tuple(
                _requirement(owner, part) for part in _split_top(row.removeprefix("Requires: ").rstrip("."))
            )
        elif row.endswith(" on every target"):
            everywhere = row
        else:
            raise SpecError(f"{owner}: unknown line in the Supported on block: {row!r}")
    return Supported(everywhere=everywhere, vendors=tuple(vendors), requires=requires)


def _requirement(owner: str, part: str) -> Requirement:
    if not (match := REQUIREMENT.match(part)):
        raise SpecError(f"{owner}: a requirement reads `VENDOR from TARGET: text`, got {part!r}")
    return Requirement(vendor=match["vendor"], target=match["target"], text=match["text"])


def _paragraphs(text: str) -> list[str]:
    return [" ".join(paragraph.split()) for paragraph in text.split("\n\n") if paragraph.strip()]


def _doc(owner: str, sections: Sequence[griffe.DocstringSection]) -> Doc:
    """The Google sections of a docstring as data. A section griffe reads that the spec does not keep is an error."""
    paragraphs: list[str] = []
    parameters: list[DocParameter] = []
    returns: str | None = None
    raises: list[DocRaise] = []
    examples: list[str] = []
    notes: list[str] = []
    for section in sections:
        match section:
            case griffe.DocstringSectionText():
                paragraphs += _paragraphs(section.value)
            case griffe.DocstringSectionParameters():
                parameters = [
                    DocParameter(name=p.name, annotation=_text(p.annotation), description=p.description)
                    for p in section.value
                ]
            case griffe.DocstringSectionReturns():
                returns = " ".join(item.description for item in section.value)
            case griffe.DocstringSectionRaises():
                raises = [
                    DocRaise(exception=_text(item.annotation) or "", description=item.description)
                    for item in section.value
                ]
            case griffe.DocstringSectionExamples():
                examples = [text for _, text in section.value]
            case griffe.DocstringSectionAdmonition():
                notes.append(section.value.description)
            case _:
                raise SpecError(f"{owner}: the spec does not keep the `{section.kind.value}` section")
    return Doc(
        summary=paragraphs[0] if paragraphs else "",
        description="\n\n".join(paragraphs[1:]),
        parameters=tuple(parameters),
        returns=returns,
        raises=tuple(raises),
        examples=tuple(examples),
        notes=tuple(notes),
    )


def _text(expression: griffe.Expr | str | None) -> str | None:
    return None if expression is None else str(expression)


def _signature(function: griffe.Function) -> Signature:
    if any(p.kind is None for p in function.parameters):
        raise SpecError(f"{function.path} has an unspecified parameter kind")
    arguments = tuple(
        Argument(name=p.name, kind=str(p.kind.value), annotation=_text(p.annotation), default=_text(p.default))
        for p in function.parameters
        if p.kind is not None
    )
    return Signature(parameters=arguments, returns=_text(function.returns))


def _call_shape(call: griffe.Function) -> Signature:
    """A `__call__` overload of a form as the operation's call: its `self` is the operation, not a parameter."""
    signature = _signature(call)
    return replace(signature, parameters=signature.parameters[1:])


def _decorator_message(obj: griffe.Object) -> str | None:
    """The message of a `warnings.deprecated` decorator, read from the source of the decorator."""
    decorators = obj.decorators if isinstance(obj, griffe.Function | griffe.Class) else ()
    for decorator in decorators:
        call = ast.parse(str(decorator.value), mode="eval").body
        if isinstance(call, ast.Call) and ast.unparse(call.func) in DEPRECATED_CALLS:
            return ast.literal_eval(call.args[0])
    return None


def _deprecation(obj: griffe.Object, callouts: Sequence[Callout]) -> str | None:
    """The decorator's message, once it agrees with the `.. deprecated::` directive: one of the two without the other is
    an error, since the decorator is the source of truth and the directive is what the docs show."""
    message = _decorator_message(obj)
    directives = [callout for callout in callouts if callout.kind == "deprecated"]
    if (message is None) != (not directives) or len(directives) > 1:
        raise SpecError(f"{obj.path}: the warnings.deprecated decorator and the `.. deprecated::` directive disagree")
    return message


def _final(obj: griffe.Object | griffe.Alias) -> griffe.Object | None:
    """The object an alias names, or None when it names something outside krn, which the spec does not describe."""
    with suppress(griffe.AliasResolutionError):
        return obj.final_target if isinstance(obj, griffe.Alias) else obj
    return None


class Api:
    """The public API: the modules `krn.__all__` exports and the documented modules, each with its public members."""

    def __init__(self, package: griffe.Module) -> None:
        self.package = package

    def bound(self, module: griffe.Module, name: str) -> griffe.Object | None:
        """What `name` is in `module` at run time: an import of that name wins over a submodule that shares it."""
        if (target := module.imports.get(name, "")).startswith("krn."):
            return _final(self.package[target.removeprefix("krn.")])
        return _final(module.members[name])

    def modules(self) -> list[dict[str, Json]]:
        found = {"krn": self.package}
        for name in self.package.exports or []:
            if isinstance(target := self.bound(self.package, str(name)), griffe.Module):
                found[target.path] = target
        for path in DOCUMENTED_MODULES:
            target = _final(self.package[path.removeprefix("krn.")])
            if not isinstance(target, griffe.Module):
                raise SpecError(f"{path} must resolve to a module")
            found[path] = target
        return [{"module": path, "members": self.members(found[path])} for path in sorted(found)]

    def members(self, module: griffe.Module) -> list[dict[str, Json]]:
        names = module.exports if module.exports is not None else [n for n in module.members if not n.startswith("_")]
        members = []
        for name in sorted(str(name) for name in names):
            obj = self.bound(module, name)
            if obj is None or isinstance(obj, griffe.Module) or obj.path.split(".")[0] != "krn":
                continue
            members.append(self.member(name, obj))
        return members

    def member(self, name: str, obj: griffe.Object) -> dict[str, Json]:
        doc, callouts, supported = self.read(obj)
        filepath = obj.filepath
        if not isinstance(filepath, Path):
            raise SpecError(f"{obj.path} has no single source file")
        entry: dict[str, Json] = {
            "name": name,
            "kind": "",
            "defined_in": obj.module.path,
            "source": {"path": filepath.relative_to(ROOT).as_posix(), "line": obj.lineno or 0},
            "doc": asdict(doc) if doc else None,
            "callouts": [asdict(callout) for callout in callouts],
            "deprecated": _deprecation(obj, callouts),
            "supported": asdict(supported) if supported else None,
            "signature": None,
            "overloads": [],
            "methods": [],
            "annotation": None,
            "value": None,
        }
        match obj:
            case griffe.Function():
                entry |= {"kind": "function", "signature": asdict(_signature(obj))}
                entry["overloads"] = [asdict(overload) for overload in self.overloads(obj)]
            case griffe.Class():
                entry |= {"kind": "class", "methods": [self.method(m) for m in _methods(obj)]}
                if isinstance(init := obj.members.get("__init__"), griffe.Function):
                    entry["signature"] = asdict(_signature(init))
            case griffe.TypeAlias():
                entry |= {"kind": "type alias", "value": _text(obj.value)}
            case griffe.Attribute():
                entry |= {"kind": "constant", "annotation": _text(obj.annotation), "value": _text(obj.value)}
            case _:
                raise SpecError(f"{obj.path}: the spec has no kind for {type(obj).__name__}")
        return entry

    def method(self, obj: griffe.Function) -> dict[str, Json]:
        return self.member(obj.name, obj)

    def overloads(self, obj: griffe.Function) -> list[Signature]:
        """The call shapes a function states. An operation written as a form states them on the form's `__call__`, so
        those are its overloads, and the function's own signature is the union of them."""
        for decorator in obj.decorators:
            name = str(decorator.value)
            if name in FORMS and isinstance(form := self.bound(obj.module, name), griffe.Class):
                if not isinstance(call := form.members.get("__call__"), griffe.Function):
                    raise SpecError(f"{obj.path}: the form {name} states no __call__ overloads")
                return [_call_shape(overload) for overload in call.overloads or ()]
        return [_signature(overload) for overload in obj.overloads or ()]

    def read(self, obj: griffe.Object) -> tuple[Doc | None, tuple[Callout, ...], Supported | None]:
        if not obj.docstring or not obj.docstring.value.strip():
            return None, (), None
        return read_docstring(obj.path, obj.docstring.value)


def _methods(cls: griffe.Class) -> list[griffe.Function]:
    return [m for name, m in sorted(cls.members.items()) if isinstance(m, griffe.Function) and not name.startswith("_")]


@value
class ExampleHeader:
    """What the docstring of an example says: title, teaching text and the metadata block at its end. A sketch has
    no docstring, so its milestone is None and its lists are empty."""

    title: str
    description: str
    milestone: int | None
    topics: tuple[str, ...]
    needs: tuple[str, ...]
    planned: str | None = None


def read_example_header(name: str, docstring: str, milestones: int) -> ExampleHeader:
    """The header of an example docstring: title, teaching text, then `Milestone:`, `Topics:` and `Needs:` lines, and a
    `Planned:` line when the example is planned.

    name: the example, for errors.
    milestones: how many milestones the roadmap has; `Milestone:` numbers one of them.
    """
    title, _, rest = docstring.partition("\n")
    if not title.strip():
        raise SpecError(f"{name} needs a module docstring whose first line is its title")
    body, _, block = rest.rpartition("\n\n")
    fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
    keys = {key.strip() for key in fields}
    if not {"Milestone", "Topics", "Needs"} <= keys <= {"Milestone", "Topics", "Needs", "Planned"}:
        raise SpecError(f"{name}: the docstring must end with a block of `Milestone:`, `Topics:` and `Needs:` lines")
    milestone = fields["Milestone"].strip()
    if not milestone.isdigit() or not 0 <= int(milestone) < milestones:
        raise SpecError(f"{name}: `Milestone:` is a number from 0 to {milestones - 1}, got {milestone!r}")
    needs = fields["Needs"].strip()
    return ExampleHeader(
        title=title.strip(),
        description=" ".join(body.split()),
        milestone=int(milestone),
        topics=tuple(topic.strip() for topic in fields["Topics"].split(",") if topic.strip()),
        needs=() if needs == NO_NEEDS else tuple(need.strip() for need in needs.split(",")),
        planned=fields["Planned"].strip() if "Planned" in fields else None,
    )


GROUPS = (
    "baseline",
    "language",
    "numerics",
    "diagnostics",
    "threads",
    "tiles",
    "dense",
    "workloads",
    "launch",
    "debugging",
)
EXAMPLE_NAME = re.compile(r"^(?P<number>[0-9]{3})_(?P<group>[a-z]+)_(?P<name>[a-z0-9_]+)$")
EXAMPLE_FILES = {"working": (".py", ".ipynb"), "planned": (".py", ".ipynb", ".md")}
SKETCH_TITLE = re.compile(r"^# (?P<title>.+)$", re.MULTILINE)


@value
class Example:
    """A numbered example file: its folder is its status, and its file name gives its number, group and name."""

    path: Path
    status: str
    number: int
    group: str
    name: str
    header: ExampleHeader
    source: str | None

    @property
    def id(self) -> str:
        return self.path.stem


def _example_files(root: Path) -> list[Path]:
    """The numbered files of both folders; a suffix its folder does not admit is refused by name."""
    files: list[Path] = []
    for status, suffixes in EXAMPLE_FILES.items():
        for path in sorted((root / status).glob("[0-9][0-9][0-9]_*")):
            if path.suffix not in suffixes:
                raise SpecError(f"{path.name}: a {status} example is one of {', '.join(suffixes)}")
            files.append(path)
    return files


def _names(path: Path) -> tuple[int, str, str]:
    """The number, group and name of an example, read from `NNN_<group>_<name>`: the hundreds digit names the group, and
    the group token must spell that name."""
    if not (match := EXAMPLE_NAME.fullmatch(path.stem)):
        raise SpecError(f"{path.name} must be named `NNN_<group>_<name>`")
    number, group = int(match["number"]), match["group"]
    if (hundreds := GROUPS[number // 100]) != group:
        raise SpecError(f"{path.name}: its hundreds digit is the `{hundreds}` group, not `{group}`")
    return number, group, match["name"]


def _example_text(path: Path) -> tuple[str, str]:
    """The docstring an example's header is read from, and its source: a script's own text, or a notebook's header
    cell and its code cells."""
    if path.suffix == ".ipynb":
        notebook = read_notebook(path)
        return notebook.docstring, notebook.source
    text = path.read_text()
    return ast.get_docstring(ast.parse(text)) or "", text


def _sketch_title(path: Path) -> str:
    if not (match := SKETCH_TITLE.search(path.read_text())):
        raise SpecError(f"{path.name} needs a `# ` heading, which is its title")
    return match["title"].strip()


def _read_example(path: Path, milestones: int) -> Example:
    """A numbered file read as an example. A `.md` sketch has its first heading as its title and no source; a `Planned:`
    line belongs to a planned example only."""
    number, group, name = _names(path)
    status = path.parent.name
    if path.suffix == ".md":
        header = ExampleHeader(title=_sketch_title(path), description="", milestone=None, topics=(), needs=())
        return Example(path=path, status=status, number=number, group=group, name=name, header=header, source=None)
    docstring, source = _example_text(path)
    header = read_example_header(path.name, docstring, milestones)
    if status == "working" and header.planned is not None:
        raise SpecError(f"{path.name}: a `Planned:` line belongs to a planned example, not a working one")
    return Example(path=path, status=status, number=number, group=group, name=name, header=header, source=source)


def _refuse_repeated_numbers(read: Sequence[Example]) -> None:
    """Two examples with one number share an ID, in either folder, so the build names both files and stops."""
    by_number: dict[int, list[str]] = {}
    for example in read:
        by_number.setdefault(example.number, []).append(f"{example.status}/{example.path.name}")
    if repeated := {number: names for number, names in by_number.items() if len(names) > 1}:
        raise SpecError(f"examples share a number, and so an ID: {repeated}")


def _refuse_cycles(needs: Mapping[str, Sequence[str]]) -> None:
    """A `Needs:` cycle is refused by the IDs on it, since no order puts each example after its needs."""
    try:
        TopologicalSorter(needs).prepare()
    except CycleError as error:
        raise SpecError(f"`Needs:` forms a cycle {error.args[1]}") from error


def _entry(root: Path, example: Example) -> dict[str, Json]:
    header = example.header
    return {
        "id": example.id,
        "status": example.status,
        "group": example.group,
        "milestone": header.milestone,
        "number": example.number,
        "name": example.name,
        "title": header.title,
        "description": header.description,
        "topics": list(header.topics),
        "needs": list(header.needs),
        "planned_reason": header.planned,
        "path": example.path.relative_to(root.parent).as_posix(),
        "source": example.source,
    }


def examples(root: Path, milestones: int) -> list[dict[str, Json]]:
    """Read the numbered examples of `working/` and `planned/` in `root`, in number order.

    An ID is the file stem, so a `Needs:` names an example in either folder, and each entry records its `status` from
    its folder. A script and a notebook are read alike: a notebook's header is its first markdown cell. A `.md` sketch
    in `planned/` is an entry with its title only.
    milestones: how many milestones the roadmap has, which bounds every `Milestone:`.
    """
    read = [_read_example(path, milestones) for path in _example_files(root)]
    _refuse_repeated_numbers(read)
    ids = {example.id for example in read}
    for example in read:
        if missing := [need for need in example.header.needs if need not in ids]:
            raise SpecError(f"{example.id}: `Needs:` names {missing}, which are not examples")
    _refuse_cycles({example.id: example.header.needs for example in read})
    return [_entry(root, example) for example in sorted(read, key=attrgetter("number"))]


def milestones(folder: Path = ROADMAP) -> list[str]:
    """The title of each milestone folder `NN-name/`, in order, read from the heading of its README."""
    return [_milestone_title(path / "README.md") for path in sorted(folder.glob("[0-9][0-9]-*")) if path.is_dir()]


def _milestone_title(readme: Path) -> str:
    heading = readme.read_text(encoding="utf-8").splitlines()[0]
    if not (match := MILESTONE.match(heading)):
        raise SpecError(f"{readme} must start with a heading `# [ ] Title {{#id}}`, got {heading!r}")
    return match["title"]


def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def git_sha() -> str:
    """The commit the tree is at, or `uncommitted` for a working tree with no commit to name (a local preview)."""
    state = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if state.returncode or state.stdout:
        return UNCOMMITTED
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    return result.stdout.strip() if result.returncode == 0 else UNCOMMITTED


def build() -> dict[str, Json]:
    """The spec of the working tree."""
    package = griffe.load("krn", search_paths=[SOURCE], allow_inspection=False)
    if not isinstance(package, griffe.Module):
        raise SpecError("krn must resolve to a module")
    titles = milestones()
    return {
        "schema": f"{SCHEMA_ID}/{SCHEMA_VERSION}",
        "version": version(),
        "git_sha": git_sha(),
        "date": date.today().isoformat(),
        "python": platform.python_version(),
        "api": Api(package).modules(),
        "milestones": titles,
        "examples": examples(EXAMPLES, len(titles)),
    }


def dumps_spec(spec: dict[str, Json]) -> str:
    """The spec as JSON with sorted keys, so the same tree always gives the same bytes."""
    return json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def records(value: Json) -> list[Mapping[str, Json]]:
    """Require a JSON object sequence at a schema boundary."""
    if not isinstance(value, list | tuple) or not all(isinstance(entry, Mapping) for entry in value):
        raise SpecError("expected an array of objects")
    return [entry for entry in value if isinstance(entry, Mapping)]


def callout_count(spec: dict[str, Json]) -> int:
    members = [m for module in records(spec["api"]) for m in records(module["members"])]
    members += [method for member in members for method in records(member["methods"])]
    return sum(len(records(member["callouts"])) for member in members)


def summarize(spec: dict[str, Json], text: str) -> None:
    for module in records(spec["api"]):
        LOG.info("%-18s %4d members", module["module"], len(records(module["members"])))
    LOG.info("callouts %d, examples %d", callout_count(spec), len(records(spec["examples"])))
    LOG.info("spec %d bytes", len(text.encode()))


@APP.default
def main(
    *,
    out: Annotated[Path, cyclopts.Parameter(help="directory of the spec file")] = DEFAULT_OUT,
    check: Annotated[
        bool, cyclopts.Parameter(help="fail when the file in --out is not what the builder writes")
    ] = False,
) -> None:
    """Write `krn-spec-<version>.json`, or with `--check` exit non-zero when the file in `--out` differs from it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    spec = build()
    text = dumps_spec(spec)
    path = out / f"krn-spec-{spec['version']}.json"
    summarize(spec, text)
    if check:
        if not path.exists() or path.read_text() != text:
            LOG.error("%s is stale: run `mb run --env krn krn-spec`", path)
            raise SystemExit(1)
        return
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    LOG.info("wrote %s", path)


if __name__ == "__main__":
    APP()
