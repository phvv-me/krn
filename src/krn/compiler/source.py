"""Reads a kernel file with `ast`, never importing it (the API bodies are signature-only), and evaluates annotation
ASTs against the names the file imports from `krn`, so forward references and names that cannot be imported are
safe. Those names are the real objects of the package (`T.f16`, `T.fp.mmax(16)`, `AUTO`, `Feature`), found by import."""

import ast
import builtins
import hashlib
import inspect
import itertools
import linecache
import sys
import sysconfig
import threading
from collections import ChainMap, Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import is_dataclass
from enum import Enum, StrEnum, auto
from functools import cache, cached_property
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Literal, TypeAliasType, cast, get_args, get_origin

from .._internals.dataclass import node
from .._internals.forms import Form
from ..errors import CaptureError, Span, UnknownName
from ..frontend.kernel import Kernel
from ..frontend.records import STRUCT_FILE, declared_struct
from ..types.numbers.floating import cfp, fp
from ..types.numbers.integer import Integer
from .dtypes import (
    COMPLEX,
    PY_BOOL,
    PY_FLOAT,
    PY_INT,
    STORED_COMPLEX,
    Dtype,
    Sketch,
    complex_of,
    from_sketch,
    is_sketch_type,
)
from .ir import TensorType

type FuncOrClass = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
type Resolved = Dtype | TensorType | StructDef

TENSOR_RANKS = {"Vector": 1, "Matrix": 2, "Tensor3": 3}
PY_NAMES = {"int": PY_INT, "float": PY_FLOAT}
KERNEL_DECORATORS = frozenset({"kernel", "family", "variant"})
FOLDABLE = frozenset({"int", "bool"})
STATELESS_BASES = frozenset({"ABC", "abc.ABC", "object"})  # bases that add no field or method
METHOD_MARKERS = frozenset({"kernel", "abstractmethod"})  # decorators that leave a method a plain function to call


class Role(StrEnum):
    """What a use of a function makes it. Capture records the roles a function played; none is declared."""

    ENTRY = auto()  # launched from the host
    CALLEE = auto()  # called from a kernel and expanded where it is called
    CONFIGURED = auto()  # its first parameter is a `@struct` with `Const` fields: one specialization per configuration
    FOLDED = auto()  # called with capture-time constants only and evaluated while capturing


def plain[T](value: T) -> T | FunctionType:
    """The function behind a `Kernel` or an operation form: capture reads its source, not the wrapper around it."""
    if isinstance(value, Form):
        return value.function
    return cast(FunctionType, value.fn) if isinstance(value, Kernel) else value  # a Kernel wraps the function it marks


type Location = tuple[str, int]  # the file of a definition and the line its first decorator (or def) starts at


def first_line(fn: FuncOrClass) -> int:
    return min([d.lineno for d in fn.decorator_list] + [fn.lineno])


def location_of(function: FunctionType) -> Location:
    """Where a function is defined: the key a registered body is found by, the same from its code and from its tree."""
    code = function.__code__
    return str(Path(code.co_filename).resolve()), code.co_firstlineno


def runtime_module(path: str) -> ModuleType | None:
    """The loaded module whose file is `path`, or None when none is loaded from it (exec text, a notebook cell). Only
    the modules imported since the last lookup are read, and a miss is remembered until the next import, so a module
    imported after a miss is found and a repeated miss costs no resolution."""
    with _LOCK:
        _read_new_modules()
        if (module := _LOADED.get(path)) is not None:
            return module
        if path in _MISSING:
            return None
        if (module := _LOADED.get(str(Path(path).resolve()))) is not None:
            return module
        _MISSING.add(path)
        return None


def _read_new_modules() -> None:
    """Records the file of each module imported since the last read, and forgets the misses an import may have ended."""
    fresh = [name for name in list(sys.modules) if name not in _SCANNED]
    if not fresh:
        return
    _SCANNED.update(fresh)
    _MISSING.clear()
    for name in fresh:
        loaded = sys.modules[name]
        loaded_file = getattr(loaded, "__file__", None)
        if loaded_file is not None:
            _LOADED[loaded_file] = loaded
            _LOADED[str(Path(loaded_file).resolve())] = loaded


_LOADED: dict[str, ModuleType] = {}  # the loaded module of each file, by its path and by its resolved path
_SCANNED: set[str] = set()  # the names of the sys.modules entries already read
_MISSING: set[str] = set()  # the paths no loaded file matched, until a module is imported
_LOCK = threading.Lock()  # the scan and the lookup run as one step, so a lookup never sees a half-filled index


@cache
def _private_sources() -> tuple[str, ...]:
    """The roots of the sources a user's program does not own: krn, the standard library and packages."""
    paths = sysconfig.get_paths()
    return tuple(str(Path(p).resolve()) for p in (PACKAGE, paths["stdlib"], paths["purelib"]))


def source_closure(path: Path) -> tuple[tuple[str, str], ...]:
    """The source at `path` and every user file it imports, transitively, with the digest of its text or `missing`.
    A relative import is followed from its sibling file, and an absolute import from the loaded module it names. The
    krn package, the standard library and installed packages are not a user's source, so they are not walked."""
    found: dict[str, str] = {}
    pending = [path]
    while pending:
        current = pending.pop()
        if str(current) in found:
            continue
        module = Module.find(current)
        if module is None:
            found[str(current)] = "missing"
            continue
        found[str(current)] = module.digest
        # a package's `__init__.py` is read for the names it re-exports, not walked: inside krn it imports the package
        pending.extend(sibling for sibling, _ in module.imports.values() if sibling.name != "__init__.py")
        pending.extend(_absolute_sources(module))
    return tuple(sorted(found.items()))


def _from_krn(value: object) -> bool:
    """Whether a value belongs to the krn package, whose source is not the user's."""
    if isinstance(value, Kernel):
        return False
    owner = value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", "")
    return isinstance(owner, str) and owner.startswith("krn")


def _binds(value: object) -> bool:
    """Whether a namespace value is one a kernel names by value: a krn object, a kernel or function, or a struct."""
    return (
        _from_krn(value)
        or isinstance(value, Kernel | FunctionType)
        or (isinstance(value, type) and is_dataclass(value))
    )


def _user_file(value: object) -> str | None:
    """The file of a user's struct, kernel or function, or None for a krn object, whose source is the package."""
    if _from_krn(value):
        return None
    source = value.fn if isinstance(value, Kernel) else value
    return _source_file(source) if isinstance(source, type | FunctionType) else None


def _source_file(value: type | FunctionType) -> str | None:
    """The file of a struct, kernel or function. A struct records its file when it is declared, because a class in a
    notebook cell has no module file that `inspect` reads."""
    if isinstance(value, type) and (file := vars(value).get(STRUCT_FILE)) is not None:
        return file
    try:
        return inspect.getsourcefile(value)
    except TypeError:  # a class with no module file, which is not a struct of krn
        return None


def bound_closure(path: Path) -> tuple[tuple[str, str], ...]:
    """The digest of each user file that the namespace of the kernel at `path` binds (`Module.bind`): a notebook's cell
    that defines a struct or a kernel the kernel names. It is a capture's key, and kept out of `source_closure`, which
    the operation bodies compare against their registration."""
    module = Module.find(path)
    if module is None:
        return ()
    found = [(file, Module.find(Path(file))) for file in module.bound_files]
    files = sorted((file, found_module.digest if found_module else "missing") for file, found_module in found)
    # a bound constant that a call reads as a mode (`mode = T.rd` in an earlier cell) selects another operation
    modes = sorted((name, repr(value)) for name, value in module.bound.items() if isinstance(value, Enum))
    return (*files, *modes)


def _absolute_sources(module: Module) -> list[Path]:
    """The files of the loaded modules that the file's absolute imports name, outside the private sources."""
    found: list[Path] = []
    for name in module.absolute_imports:
        loaded_file = getattr(sys.modules.get(name), "__file__", None)
        if loaded_file is None or not loaded_file.endswith(".py"):
            continue
        resolved = _resolved(loaded_file)
        if not resolved.startswith(_private_sources()):
            found.append(Path(resolved))
    return found


@cache
def _resolved(file: str) -> str:
    return str(Path(file).resolve())


def callee_name(func: ast.expr) -> str | None:
    """The name a call is known by: `f` for `f(...)` and `m` for `owner.m(...)`."""
    match func:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=attr):
            return attr
    return None


def decorators(node: FuncOrClass) -> list[str]:
    """Decorator names, looking through calls: `@requires(...)` is `requires`."""
    names = (d.func if isinstance(d, ast.Call) else d for d in node.decorator_list)
    return [n.id if isinstance(n, ast.Name) else n.attr for n in names if isinstance(n, ast.Name | ast.Attribute)]


PACKAGE = Path(__file__).resolve().parents[1]


def host_declaration(file: Path, found: FuncOrClass) -> bool:
    """A plain function of the krn package, such as `krn.math.min`, is a declaration: a call dispatches on its module
    and name where it is written, and its body is never inlined, in its own file as much as in an importing one."""
    return _in_package(file) and isinstance(found, ast.FunctionDef) and not KERNEL_DECORATORS & set(decorators(found))


@cache
def _in_package(file: Path) -> bool:
    """Whether a source file is one of the krn package, resolved once a file: capture asks at every name it looks up."""
    return file.resolve().is_relative_to(PACKAGE)


def foldable(fn: ast.FunctionDef) -> bool:
    """Whether a call with capture-time constants is evaluated while capturing: the body is one `return` of an
    expression (after an optional docstring) and every parameter and the result is an `int` or a `bool`."""
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    arguments = fn.args
    return (
        len(body) == 1
        and isinstance(body[0], ast.Return)
        and body[0].value is not None
        and not (arguments.defaults or arguments.kwonlyargs or arguments.vararg or arguments.kwarg)
        and all(
            isinstance(a, ast.Name) and a.id in FOLDABLE for a in [*(p.annotation for p in arguments.args), fn.returns]
        )
    )


@node
class FieldDef:
    name: str
    annotation: ast.expr
    default: ast.expr | None
    span: Span

    @property
    def is_const(self) -> bool:
        return isinstance(self.annotation, ast.Subscript) and ast.unparse(self.annotation.value).endswith("Const")

    @property
    def is_bool(self) -> bool:
        """Whether a `Const[bool]` field, which takes a bool and no number."""
        return isinstance(self.annotation, ast.Subscript) and ast.unparse(self.annotation.slice) == "bool"

    @property
    def is_float(self) -> bool:
        """Whether a `Const[float]` field, the one kind of constant that is not an integer."""
        return isinstance(self.annotation, ast.Subscript) and ast.unparse(self.annotation.slice) == "float"


@node
class StructDef:
    name: str
    type_params: tuple[str, ...]
    fields: tuple[FieldDef, ...]
    methods: dict[str, ast.FunctionDef]  # the methods a receiver of this class has: its own over its base's
    module: Module
    span: Span
    base: StructDef | None = None
    own: tuple[ast.FunctionDef, ...] = ()  # the methods this class's body defines, by identity

    def defining(self, method: ast.FunctionDef) -> StructDef | None:
        """The class of this chain whose own body defines `method`, this class first, or None if none does."""
        if any(method is own for own in self.own):
            return self
        return self.base.defining(method) if self.base is not None else None


def _type_checking(node: ast.stmt) -> bool:
    """Whether a statement is `if TYPE_CHECKING:`, whose imports exist for type checkers only."""
    return isinstance(node, ast.If) and ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING")


def _assigned(node: ast.stmt) -> list[str]:
    """The names a top-level `X = ...` or `X: T = ...` binds."""
    match node:
        case ast.Assign(targets=targets):
            return [t.id for t in targets if isinstance(t, ast.Name)]
        case ast.AnnAssign(target=ast.Name(id=name)):
            return [name]
    return []


def _alias_of(node: ast.stmt) -> tuple[str, ast.Assign | ast.TypeAlias] | None:
    """`Name = expr` and `type Name = expr` at module level: a name an annotation may use before its definition."""
    match node:
        case ast.Assign(targets=[ast.Name(id=name)]) | ast.TypeAlias(name=ast.Name(id=name)):
            return name, node
    return None


def slice_args(subscript: ast.expr) -> list[ast.expr]:
    """The arguments of a subscript: `a, b` in `X[a, b]`, and `a` alone in `X[a]`."""
    return subscript.elts if isinstance(subscript, ast.Tuple) else [subscript]


# every text parsed, unbounded: a bound below krn's own closure re-parsed it at each declaration (24 s imports)
PARSED: dict[tuple[Path, str], Module] = {}


def _text(path: Path) -> tuple[Path, str] | None:
    """The name and text of the source at `path`: a file's bytes under its resolved name, else the lines a notebook cell
    or `exec` registered with linecache under that name, which keeps its own name. None when neither has the text."""
    try:
        return path.resolve(strict=True), path.read_text()
    except OSError:  # no file, a directory, a zip member or a file without read permission: linecache may hold it
        text = "".join(linecache.getlines(str(path)))
        return (path, text) if text else None


def _without_metadata(tree: ast.Module) -> ast.Module:
    """Each parameter annotation `Annotated[T, ...]` read as `T`, in place. The metadata is a layout assertion that a
    launch reads through annotationlib, so capture reads the type alone."""
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
                if arg.annotation is not None:
                    arg.annotation = _bare_type(arg.annotation)
    return tree


def _bare_type(annotation: ast.expr) -> ast.expr:
    """The type of an `Annotated` annotation, written inline or quoted; any other annotation is returned as it is."""
    match annotation:
        case ast.Subscript(
            value=ast.Name(id="Annotated") | ast.Attribute(attr="Annotated"), slice=ast.Tuple(elts=[base, *_])
        ):
            return base
        case ast.Constant(value=str() as text):
            try:
                parsed = ast.parse(text, mode="eval").body
            except SyntaxError:
                return annotation
            bare = _bare_type(parsed)
            if bare is parsed:
                return annotation
            return ast.copy_location(ast.Constant(value=ast.unparse(bare)), annotation)
    return annotation


class Module:
    """One parsed source: a file, or the text of a notebook cell under its name. Names it imports with a relative import
    are found lazily in the sibling files."""

    def __init__(self, path: Path, text: str) -> None:
        self.path = path
        self.file = str(path)
        self.tree = _without_metadata(ast.parse(text, filename=self.file))
        self.digest = hashlib.sha256(text.encode()).hexdigest()  # of the text the tree came from, for a capture's key
        checked = [s for n in self.tree.body if isinstance(n, ast.If) and _type_checking(n) for s in n.body]
        statements = [*self.tree.body, *checked]
        self.defs: dict[str, FuncOrClass] = {
            n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        }
        self.imports: dict[str, tuple[Path, str]] = {
            (a.asname or a.name): (self._sibling(n), a.name)
            for n in statements
            if isinstance(n, ast.ImportFrom) and n.level
            for a in n.names
        }
        self.aliases: dict[str, ast.Assign | ast.TypeAlias] = {
            pair[0]: pair[1] for n in statements if (pair := _alias_of(n))
        }
        self.bound: dict[str, Sketch] = {}  # the values of the kernel's namespace that this text uses, by name (`bind`)
        self.bound_files: tuple[str, ...] = ()  # the user files those values come from, for a capture's key
        self.namespace: Mapping[str, Sketch] = {}  # the kernel's namespace as `bind` saw it, naming this text's kernels
        # Module state a kernel cannot read: it is captured from source, so a value here is not part of its cache key
        self.variables = frozenset(name for n in self.tree.body for name in _assigned(n))
        self.constants = self._constants()  # the exception: names bound once to number literals
        self._resolved: dict[str, Sketch] | None = None
        # What only a type checker imports: annotations may name it, so it is imported when one first does
        self._type_only: dict[str, ast.ImportFrom] = {
            (a.asname or a.name): n for n in checked if isinstance(n, ast.ImportFrom) for a in n.names
        }
        self._expanding: list[str] = []  # the aliases being resolved, to refuse a cycle by name

    @cached_property
    def absolute_imports(self) -> tuple[str, ...]:
        """The dotted names this text imports absolutely, anywhere in it, each one a module it may name.
        A `from a import b` gives `a` and `a.b`. The tree is walked once: every operation of a file asks for its
        closure when it is declared, and a walk per operation was most of the time `import krn` took."""
        names: list[str] = []
        for statement in ast.walk(self.tree):
            if isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
                names += [statement.module, *(f"{statement.module}.{alias.name}" for alias in statement.names)]
            elif isinstance(statement, ast.Import):
                names += [alias.name for alias in statement.names]
        return tuple(names)

    @property
    def names(self) -> dict[str, Sketch]:
        """The `krn` objects this file imports, found the first time a name is looked up. Found at parse time, the
        import ran inside `krn`'s own import, through the closure walk of an `@operation` decorator."""
        if self._resolved is None:
            self._resolved = self._package_names(self.tree.body)
        return self._resolved

    @staticmethod
    def _is_number(written: ast.expr) -> bool:
        """Whether an expression is a number literal, with or without a sign."""
        match written:
            case ast.Constant(value=int() | float() as value):
                return not isinstance(value, bool)
            case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=ast.Constant(value=int() | float() as value)):
                return not isinstance(value, bool)
        return False

    def _constants(self) -> dict[str, ast.expr]:
        """The module constants a kernel may read, each with the expression that writes it.

        One is a name bound once at module level to a number literal or to a tuple of number literals. A kernel
        reads the literal from the text, never the value the name holds when the kernel runs, so the constant is in
        the digest a capture is keyed by, as the kernel's own literals are."""
        bound = Counter(name for statement in self.tree.body for name in _assigned(statement))
        found: dict[str, ast.expr] = {}
        for statement in self.tree.body:
            if not isinstance(statement, ast.Assign | ast.AnnAssign) or statement.value is None:
                continue
            value, names = statement.value, _assigned(statement)
            parts = value.elts if isinstance(value, ast.Tuple) else [value]
            if len(names) == 1 and bound[names[0]] == 1 and parts and all(self._is_number(part) for part in parts):
                found[names[0]] = value
        return found

    def imported_constant(self, name: str) -> ast.expr | None:
        """The literal of a constant this file imports from a sibling module, or None.

        It is read from that module's text; the sibling is in the source closure a capture is keyed by, so an edit to
        it recompiles."""
        if name not in self.imports:
            return None
        file, original = self.imports[name]
        if (sibling := Module.find(file)) is None:
            return None
        return sibling.constants.get(original) or sibling.imported_constant(original)

    def _sibling(self, node: ast.ImportFrom) -> Path:
        """The file a relative import reads: the module's own file, or its package's `__init__.py`."""
        base = self.path.parent.joinpath(*[".."] * (node.level - 1))
        named = base.joinpath(*(node.module or "").split("."))
        # `from . import x` names the package itself, whose `__init__.py` would read its own imports again
        return named / "__init__.py" if node.module and named.is_dir() else named.with_suffix(".py")

    def _package_names(self, statements: Iterable[ast.stmt]) -> dict[str, Sketch]:
        """Resolve `krn` imports and itertools' chain spelling. Missing package names stay undefined."""
        found: dict[str, Sketch] = {}
        for item in statements:
            if isinstance(item, ast.Import):
                for alias in item.names:
                    if alias.name == "itertools":
                        found[alias.asname or alias.name] = itertools
                    elif alias.name == "krn" or alias.name.startswith("krn."):
                        package = import_module(alias.name)
                        found[alias.asname or "krn"] = package if alias.asname else import_module("krn")
            if isinstance(item, ast.ImportFrom) and not item.level and item.module == "itertools":
                for alias in item.names:
                    if alias.name == "chain":
                        found[alias.asname or alias.name] = itertools.chain
            if not isinstance(item, ast.ImportFrom):
                continue
            module_name = item.module or ""
            root = Path(__file__).resolve().parents[2]
            if item.level and self.path.is_relative_to(root / "krn"):
                package_name = ".".join(self.path.parent.relative_to(root).parts)
                module_name = resolve_name("." * item.level + module_name, package_name)
            if module_name.split(".")[0] == "krn":
                package = import_module(module_name)
                for alias in item.names:
                    try:
                        found[alias.asname or alias.name] = plain(getattr(package, alias.name))
                    except AttributeError:
                        try:
                            found[alias.asname or alias.name] = import_module(f"{package.__name__}.{alias.name}")
                        except ModuleNotFoundError:
                            continue
        return found

    @classmethod
    def read(cls, path: Path) -> Module:
        """The module at `path`, which must have source text (see `find`)."""
        if (module := cls.find(path)) is None:
            raise CaptureError(
                Span(str(path), 1, 1),
                f"`{path}` has no source text, so the code in it cannot be captured: define the kernel in a file or in "
                "a notebook cell",
            )
        return module

    @classmethod
    def find(cls, path: Path) -> Module | None:
        """The module at `path` as its text is now, or None when neither the file nor linecache has the text. A parse is
        reused while the text is unchanged, so an edit made in a running process reaches the next capture."""
        if (found := _text(path)) is None:
            return None
        name, text = found
        key = (name, hashlib.sha256(text.encode()).hexdigest())
        try:
            return PARSED[key]
        except KeyError:
            return PARSED.setdefault(key, cls(name, text))

    def span(self, node: ast.AST) -> Span:
        return Span.of(self.file, node)

    def lookup(self, name: str) -> tuple[Module, FuncOrClass] | None:
        if name in self.defs:
            found = self.defs[name]
            return None if host_declaration(Path(self.file), found) else (self, found)
        if name in self.imports:
            file, original = self.imports[name]
            sibling = Module.find(file)
            return sibling.lookup(original) if sibling is not None else None
        value = self.known(name) or declared_struct(name)  # a struct argument whose class this file never names
        if isinstance(value, FunctionType):
            file = _source_file(value)
            module = Module.find(Path(file)) if file is not None else None
            if module is not None:
                module.bind(value.__globals__)
                found = module.lookup(value.__name__)
                if found and KERNEL_DECORATORS & set(decorators(found[1])):
                    return found
        if isinstance(value, type) and is_dataclass(value):  # a struct imported from a krn module, read as a sibling's
            file = _source_file(value)
            module = Module.find(Path(file)) if file is not None else None
            if module is not None:
                # the field annotations of a struct name krn through the namespace of its own cell
                module.bind(value.__init__.__globals__)
                return module.lookup(value.__name__)
        return None

    def method(self, name: str) -> tuple[Module, FuncOrClass | None]:
        """The method `Class.method` of a class of this file, the kernel a host call on a struct's method launches."""
        cls, _, method = name.partition(".")
        found = self.lookup(cls)
        if found is None or not isinstance(found[1], ast.ClassDef):
            return self, None
        module, node = found
        return module, next((s for s in node.body if isinstance(s, ast.FunctionDef) and s.name == method), None)

    def kernel(self, name: str) -> ast.FunctionDef:
        module, fn = self.method(name) if "." in name else (self.lookup(name) or (self, None))
        return module.kernel_definition(fn, name)

    def kernel_definition(self, fn: ast.AST | None, name: str, *, specialized: bool = False) -> ast.FunctionDef:
        """The checked definition `fn` of the kernel `name`, which this module holds.

        A node of `.on` carries `@x.on`, the one decorator it adds to the kernel decorators."""
        if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            self.check_decorators(fn)
        if isinstance(fn, ast.AsyncFunctionDef):
            raise CaptureError(self.span(fn), "async kernels are not lowered in this slice")
        allowed = KERNEL_DECORATORS | {"on"} if specialized else KERNEL_DECORATORS
        if not isinstance(fn, ast.FunctionDef) or not allowed & set(decorators(fn)):
            raise CaptureError(Span(self.file, 1, 1), f"no @kernel function named `{name}`")
        if "fused" in decorators(fn):
            raise CaptureError(
                self.span(fn),
                f"@fused marks a helper that joins its caller's expression, and `{name}` is launched: drop @fused",
            )
        return fn

    def check_decorators(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for name in decorators(fn):
            if name in {"device", "template", "comptime"}:
                raise CaptureError(self.span(fn), f"decorator {name} was removed; write @kernel")

    def struct(self, node: ast.ClassDef) -> StructDef:
        """Fields and methods of a struct, inherited from its one base: a `@struct` class of this file whose methods the
        struct's own override. Several bases, a base from elsewhere, a field declared twice and a method decorator
        other than `@kernel` or `@abstractmethod` are refused rather than merged or dropped: a property or a static
        method is a descriptor a call would not honor.

        Generic inheritance is positional: subclass and base declare the same parameter names in the same order,
        and a subscripted base passes those names unchanged.
        """
        parameters = tuple(p.name for p in node.type_params if isinstance(p, ast.TypeVar))
        bases = [annotation for annotation in node.bases if ast.unparse(annotation) not in STATELESS_BASES]
        if len(bases) > 1:
            raise CaptureError(
                self.span(node),
                f"struct {node.name} has {len(bases)} bases: multiple inheritance is not supported, and bases are "
                "never merged; give one base and compose the others as fields",
            )
        base = None
        for annotation in bases:
            name = annotation.value if isinstance(annotation, ast.Subscript) else annotation
            parent = self.defs.get(name.id) if isinstance(name, ast.Name) else None
            if not (isinstance(parent, ast.ClassDef) and "struct" in decorators(parent)):
                raise CaptureError(
                    self.span(annotation),
                    f"base {ast.unparse(annotation)} of {node.name} is not a @struct in this file",
                )
            base = self.struct(parent)
            arguments = annotation.slice if isinstance(annotation, ast.Subscript) else None
            names = (
                tuple(ast.unparse(a) for a in arguments.elts)
                if isinstance(arguments, ast.Tuple)
                else ((ast.unparse(arguments),) if arguments is not None else ())
            )
            if base.type_params and (parameters != base.type_params or names != parameters):
                raise CaptureError(
                    self.span(annotation),
                    f"subclass {node.name} and generic base {base.name} must have the same number of type parameters "
                    "in the same order, passed positionally unchanged",
                )
        own_fields = tuple(
            FieldDef(n.target.id, n.annotation, n.value, self.span(n))
            for n in node.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
        )
        declared = {field.name for field in base.fields} if base is not None else set()
        for field in own_fields:
            if field.name in declared:
                raise CaptureError(
                    field.span,
                    f"field {field.name} of {node.name} is already declared by a base or earlier in the class: a "
                    "struct declares each field once, and a subclass adds fields rather than redeclaring them",
                )
            declared.add(field.name)
        own = tuple(n for n in node.body if isinstance(n, ast.FunctionDef) and "overload" not in decorators(n))
        for method in own:
            self.check_decorators(method)
            for decorator in method.decorator_list:
                name = ast.unparse(decorator.func if isinstance(decorator, ast.Call) else decorator)
                if name.rpartition(".")[2] not in METHOD_MARKERS:
                    raise CaptureError(
                        self.span(decorator),
                        f"method {method.name} has decorator @{name}: a struct method is a plain function, so a "
                        "descriptor such as property, staticmethod or classmethod is not supported; only @kernel and "
                        "@abstractmethod are",
                    )
        return StructDef(
            node.name,
            parameters,
            (*(base.fields if base is not None else ()), *own_fields),
            (base.methods if base is not None else {}) | {method.name: method for method in own},
            self,
            self.span(node),
            base=base,
            own=own,
        )

    def known(self, name: str) -> Sketch | None:
        """The `krn` object a name of this file stands for, or None. A name only a type checker imports is imported
        here, the first time an annotation or a lookup names it."""
        if name in self._type_only:
            self.names.update(self._package_names([self._type_only.pop(name)]))
        if (found := self.names.get(name)) is not None:
            return found
        return self.bound.get(name)

    @cached_property
    def read_names(self) -> frozenset[str]:
        """Every name the text reads or writes, found once.

        A bind runs for each function a capture looks up, so it must not walk a large module's tree each time."""
        return frozenset(node.id for node in ast.walk(self.tree) if isinstance(node, ast.Name))

    def bind(self, namespace: Mapping[str, Sketch]) -> None:
        """Name, by value from the namespace of the kernel that reads this text, the krn objects, structs and kernels
        that the text uses but neither defines nor imports. A notebook's cells share one namespace, so a struct defined
        in an earlier cell is found here, and a redefinition is found on the next capture. A plain module value is
        module state and is not bound; the files of the bound user values go into the capture's key."""
        used = self.read_names
        own = self.defs.keys() | self.imports.keys() | self.names.keys() | self.aliases.keys() | self._type_only.keys()
        # a value `_binds` admits is a krn object, a struct or a kernel, the same kinds the names table holds
        bound = {name: namespace[name] for name in used - own if name in namespace and _binds(namespace[name])}
        self.namespace = namespace
        self.bound = bound
        self.bound_files = tuple(sorted({file for value in self.bound.values() if (file := _user_file(value))}))

    def sketch(self, node: ast.expr) -> Sketch | None:
        """What a name or a dotted name refers to in `krn` through this file's imports, or None."""
        match node:
            case ast.Name(id=name):
                return self.known(name)
            case ast.Attribute(value=base, attr=attr) if (head := self.sketch(base)) is not None:
                return plain(getattr(head, attr, None))
        return None

    def is_const(self, node: ast.expr | None) -> bool:
        """Whether an annotation is `Const[...]`, written inline or as a string."""
        match node:
            case ast.Constant(value=str() as text):
                try:
                    return self.is_const(ast.parse(text, mode="eval").body)
                except SyntaxError:
                    return False  # `resolve` reports an unparsable annotation where it is used
            case ast.Subscript(value=head):
                return getattr(self.sketch(head), "__name__", None) == "Const"
        return False

    def evaluate(self, node: ast.expr) -> Sketch | None:
        """A compile-time value built from literals and `krn` names only: `T.fp.emax(8)`, `T.uint[T.L[3]]`."""
        for part in ast.walk(node):  # load the type-only names first: eval sees only what is in `names`
            if isinstance(part, ast.Name):
                self.known(part.id)
        try:
            return eval(
                compile(ast.Expression(node), self.file, "eval"), {"__builtins__": {}}, ChainMap(self.names, self.bound)
            )
        except (NameError, AttributeError, TypeError, LookupError) as error:
            raise CaptureError(self.span(node), f"cannot evaluate `{ast.unparse(node)}` at capture: {error}") from None

    def resolve(self, node: ast.expr, types: Mapping[str, Dtype] | None = None) -> Resolved:
        """Evaluate an annotation: dtypes, `T.uint[T.L[N]]`, `T.fp[...]`, `Vector/Matrix/Tensor[...]`, `Const[...]`,
        structs of this file or its relative imports, type parameters bound in `types`, and forward references."""
        match node:
            case ast.Constant(value=str() as text):
                try:
                    parsed = ast.parse(text, mode="eval").body
                except SyntaxError:
                    raise CaptureError(self.span(node), f"unsupported annotation `{text}`") from None
                for part in ast.walk(parsed):  # the failures of a string annotation point at the string in the file
                    ast.copy_location(part, node)
                return self.resolve(parsed, types)
            case ast.Name(id=name) if types and name in types:
                return types[name]
            case ast.Name(id=name) if name in PY_NAMES:
                return PY_NAMES[name]
            case ast.BinOp(left=left, op=ast.BitOr(), right=ast.Constant(value=None)):
                return self.resolve(left, types)  # `X | None`: a parameter with a default takes it for a None argument
            case ast.BinOp(left=left, op=ast.BitOr(), right=right) if self.python_number(right) or self.python_number(
                left
            ):
                # `u32 | int`: the type, and a Python number of its kind is welcome where it is expected
                typed = left if self.python_number(right) else right
                return self.resolve(typed, types)
            case ast.Name(id=name) if getattr(self.known(name), "__name__", None) == "Idx":
                return PY_INT  # an index of any integer width: the caller's type is used
            case ast.Name(id=name) if (found := self.lookup(name)) and isinstance(found[1], ast.ClassDef):
                return found[0].struct(found[1])
            case ast.Subscript(value=ast.Name(id=name)) if (found := self.lookup(name)) and isinstance(
                found[1], ast.ClassDef
            ):
                return found[0].struct(found[1])
            case ast.Subscript(value=head, slice=arg) if (kind := getattr(self.sketch(head), "__name__", None)) in (
                "Vector",
                "Matrix",
                "Tensor3",
                "Tensor",
                "Const",
            ):
                args = slice_args(arg)
                match kind:
                    case "Const":  # a `Const[bool]` is a Python bool; a plain `bool` names no krn type
                        return PY_BOOL if ast.unparse(args[0]) == "bool" else self.resolve(args[0], types)
                    case "Vector" | "Matrix" | "Tensor3":
                        return TensorType(self.dtype(args[0], types), TENSOR_RANKS[kind])
                    case _:
                        return TensorType(self.dtype(args[0], types), self.rank(args, node))
            case ast.Name(id=name) if name in self.aliases and self.known(name) is None:
                return self.alias(name, [], node, types)
            case ast.Subscript(value=ast.Name(id=name), slice=arg) if name in self.aliases and self.known(name) is None:
                return self.alias(name, slice_args(arg), node, types)
            case ast.Name() | ast.Attribute() if isinstance(found := self.sketch(node), TypeAliasType):
                return self.runtime_alias(found, node, [], types)
            case ast.Subscript(value=head, slice=arg) if isinstance(found := self.sketch(head), TypeAliasType):
                return self.runtime_alias(found, node, slice_args(arg), types)
        return self.sketch_dtype(node)

    def rank(self, args: list[ast.expr], whole: ast.expr) -> int:
        """The rank that `Tensor[E, R]` names: R is a literal, such as `T.L[2]`. A rank that is not a literal, or none,
        is refused, since the IR needs a rank and the aliases `Vector`, `Matrix` and `Tensor3` name theirs."""
        value = self.evaluate(args[1]) if len(args) > 1 else None
        literal = get_args(value) if get_origin(value) is Literal else ()
        if len(literal) != 1 or not isinstance(literal[0], int):
            raise CaptureError(
                self.span(whole),
                f"`{ast.unparse(whole)}` names no literal rank: write `Tensor[E, T.L[2]]` or `Matrix[E]`",
            )
        return literal[0]

    def runtime_alias(
        self, alias: TypeAliasType, node: ast.expr, args: list[ast.expr], types: Mapping[str, Dtype] | None
    ) -> Resolved:
        """A type alias of `krn.types`, such as `T.vf32` whose value is `Vector[f32]`, or `Rn` whose value is
        `Vector[F]` with `F` bound by an argument or its default: the element and the rank come from that value, which
        exists at runtime because the alias is written with the frontend's own types."""
        params = [(p.__name__, from_sketch(p.__default__) if p.has_default() else None) for p in alias.__type_params__]
        bound = self.bind_params(alias.__name__, params, args, types, node)
        element = get_args(alias.__value__)[0]
        kind = get_origin(alias.__value__).__name__
        if element in alias.__type_params__:
            return TensorType(bound[element.__name__], TENSOR_RANKS[kind])
        if element in (fp, Integer):  # `T.vfp` and its kin: a width that only a type parameter can bind
            raise CaptureError(
                self.span(node),
                f"`{ast.unparse(node)}` is a vector of any width, which a signature cannot name yet: write a type "
                f"parameter such as `def k[F: T.FloatingPoint](x: Vector[F])`",
            )
        dtype = self.complex_dtype(element, node) if get_origin(element) is cfp else from_sketch(element)
        return TensorType(dtype, TENSOR_RANKS[kind])

    def alias(self, name: str, args: list[ast.expr], node: ast.expr, types: Mapping[str, Dtype] | None) -> Resolved:
        """Resolve a module-level alias where its use is, so a forward reference to it works; a cycle is named. Its type
        parameters are bound by `args`, then by their defaults, and its value sees only those bindings."""
        if name in self._expanding:
            chain = " -> ".join([*self._expanding[self._expanding.index(name) :], name])
            raise CaptureError(self.span(self.aliases[name]), f"type alias cycle `{chain}`")
        definition = self.aliases[name]
        self._expanding.append(name)
        try:
            declared = definition.type_params if isinstance(definition, ast.TypeAlias) else []
            params = [(p.name, p.default_value) for p in declared if isinstance(p, ast.TypeVar)]
            return self.resolve(definition.value, self.bind_params(name, params, args, types, node))
        finally:
            self._expanding.pop()

    def bind_params(
        self,
        name: str,
        params: Sequence[tuple[str, Dtype | ast.expr | None]],
        args: list[ast.expr],
        types: Mapping[str, Dtype] | None,
        node: ast.expr,
    ) -> dict[str, Dtype]:
        """The element types of an alias's type parameters: each takes its argument in order, else its default, an
        expression of the alias's module resolved over the parameters before it. A parameter with neither is refused."""
        if len(args) > len(params):
            raise CaptureError(self.span(node), f"alias `{name}` has {len(params)} type parameters, not {len(args)}")
        bound: dict[str, Dtype] = {}
        for index, (param, default) in enumerate(params):
            if index < len(args):
                bound[param] = self.dtype(args[index], types)
            elif isinstance(default, ast.expr):
                bound[param] = self.dtype(default, bound)
            elif isinstance(default, Dtype):
                bound[param] = default
            else:
                raise CaptureError(self.span(node), f"alias `{name}` needs an element type: write `{name}[T.f32]`")
        return bound

    def undefined(self, name: str) -> bool:
        """Whether a name is nothing at all here: no `krn` import, alias, struct or function of this file."""
        bound = self.known(name) is not None or name in self.aliases or name in vars(builtins)
        return not bound and self.lookup(name) is None

    def python_number(self, node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id in ("int", "float")

    def sketch_dtype(self, node: ast.expr) -> Dtype:
        """The dtype a type expression of `krn` names stands for: `T.f16`, `T.uint[T.L[3]]`."""
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and self.undefined(root.id):
            raise UnknownName(self.span(root), f"undefined name `{root.id}` in an annotation", root.id)
        try:
            found = self.evaluate(node)
        except CaptureError:
            found = None
        if get_origin(found) is cfp:
            return self.complex_dtype(found, node)
        if not is_sketch_type(found):
            raise CaptureError(self.span(node), f"unsupported annotation `{ast.unparse(node)}`")
        return from_sketch(found)

    def complex_dtype(self, found: Sketch | None, node: ast.expr) -> Dtype:
        """The complex type of two f4e2m1, f8e4m3fn, f16, f32 or f64 parts: `c8`, `c16`, `c32`, `c64` or `c128`."""
        part = from_sketch(get_args(found)[0])
        if complex_of(part) not in COMPLEX | STORED_COMPLEX:
            raise CaptureError(
                self.span(node),
                f"complex parts must be f4e2m1 (c8), f8e4m3fn (c16), f16 (c32), f32 (c64) or f64 (c128), got {part}: "
                "each width has one complex type (#surface-narrow-complex)",
            )
        return complex_of(part)

    def dtype(self, node: ast.expr, types: Mapping[str, Dtype] | None = None) -> Dtype:
        resolved = self.resolve(node, types)
        if not isinstance(resolved, Dtype):
            raise CaptureError(self.span(node), f"`{ast.unparse(node)}` is not a number type")
        return resolved

    def literal(self, node: ast.expr) -> int:
        """The integer of `L[3]`, `T.L[3]`, `Literal[3]` or a bare 3."""
        match node:
            case ast.Constant(value=int() as value) | ast.Subscript(slice=ast.Constant(value=int() as value)):
                return value
        raise CaptureError(self.span(node), f"expected a type-level integer like L[8], got `{ast.unparse(node)}`")
