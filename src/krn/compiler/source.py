import ast
import builtins
import copy
import hashlib
import inspect
import itertools
import linecache
import os
import sys
import sysconfig
import threading
import time
from collections import ChainMap, Counter
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import is_dataclass
from enum import Enum, StrEnum, auto
from functools import cache, cached_property, lru_cache
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path
from types import FunctionType, ModuleType, UnionType
from typing import Literal, TypeAliasType, cast, get_args, get_origin

from .._internals.dataclass import node
from .._internals.forms import Form
from ..constants import PARSED_MODULES, SOURCE_FILES
from ..errors import CaptureError, Span, UnknownName
from ..frontend import kernel as kernels
from ..frontend.records import STRUCT_FILE, declared_struct, storage_axes, storage_tag
from ..runtime.budget import BoundedMap
from ..types.numbers.floating import cfp, fp
from ..types.numbers.integer import Integer
from ..types.numbers.scalar import Scalar
from .blocks import KRN_PACKAGE, in_package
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
PY_NAMES = {"int": PY_INT, "float": PY_FLOAT, "bool": PY_BOOL}
KERNEL_DECORATORS = frozenset({"kernel", "family", "variant"})
FOLDABLE = frozenset({"int", "bool"})
STATELESS_BASES = frozenset({"ABC", "abc.ABC", "object"})
METHOD_MARKERS = frozenset({"kernel", "abstractmethod"})
OPEN_HEADS = frozenset({"tuple", "list", "type", "Callable", "Kernel", "Iterator"})
ANONYMOUS = "any "


class Role(StrEnum):
    """What a use of a function makes it. Capture records the roles a function played; none is declared."""

    ENTRY = auto()
    CALLEE = auto()
    CONFIGURED = auto()
    FOLDED = auto()


def plain[T](value: T) -> T | FunctionType:
    """The function behind a `Kernel` or an operation form: capture reads its source, not the wrapper around it."""
    if isinstance(value, Form):
        return value.function
    return cast(FunctionType, value.fn) if isinstance(value, kernels.Kernel) else value


type Location = tuple[str, int]


def first_line(fn: FuncOrClass) -> int:
    return min([d.lineno for d in fn.decorator_list] + [fn.lineno])


def location_of(function: FunctionType) -> Location:
    """Where a function is defined: the key a registered body is found by, the same from its code and from its tree."""
    code = function.__code__
    return _resolved(code.co_filename), code.co_firstlineno


def runtime_module(path: str) -> ModuleType | None:
    """The loaded module whose file is `path`, or None when none is loaded from it (exec text, a notebook cell)."""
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


_LOADED: dict[str, ModuleType] = {}
_SCANNED: set[str] = set()
_MISSING: set[str] = set()
_LOCK = threading.Lock()


@cache
def _private_sources() -> tuple[str, ...]:
    """The roots of the sources a user's program does not own: krn, the standard library and packages."""
    paths = sysconfig.get_paths()
    return tuple(str(Path(p).resolve()) for p in (KRN_PACKAGE, paths["stdlib"], paths["purelib"]))


def source_closure(path: Path) -> tuple[tuple[str, str], ...]:
    """The source at `path` and every user file it imports, transitively, with the digest of its text or `missing`. A
    relative import is followed from its sibling file, and an absolute import from the loaded module it names. A file
    of krn itself is `krn` and is not followed: it cannot change in a running process (`Module.find`)."""
    found: dict[str, str] = {}
    pending = [path]
    while pending:
        current = pending.pop()
        if str(current) in found:
            continue
        if in_package(current):
            found[str(current)] = "krn"
            continue
        module = Module.find(current)
        if module is None:
            found[str(current)] = "missing"
            continue
        found[str(current)] = module.digest
        pending.extend(sibling for sibling, _ in module.imports.values() if sibling.name != "__init__.py")
        pending.extend(_absolute_sources(module))
    return tuple(sorted(found.items()))


def _belongs_to_krn[V](value: V) -> bool:
    """Whether a value belongs to the krn package, whose source is not the user's."""
    if isinstance(value, kernels.Kernel):
        return False
    owner = value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", "")
    return isinstance(owner, str) and owner.startswith("krn")


def _source_file(value: type | FunctionType) -> str | None:
    """The file of a struct, kernel or function. A struct records its file when it is declared, because a class in a
    notebook cell has no module file that `inspect` reads."""
    if isinstance(value, type) and (file := vars(value).get(STRUCT_FILE)) is not None:
        return file
    try:
        return inspect.getsourcefile(value)
    except TypeError:
        return None


def bound_closure(path: Path) -> tuple[tuple[str, str], ...]:
    """The digest of each user file that the namespace of the kernel at `path` binds (`Module.bind`): a notebook's cell
    that defines a struct or a kernel the kernel names."""
    module = Module.find(path)
    if module is None:
        return ()
    found = [(file, Module.find(Path(file))) for file in module.bound_files]
    files = sorted((file, found_module.digest if found_module else "missing") for file, found_module in found)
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


@lru_cache(maxsize=SOURCE_FILES)
def _resolved(file: str) -> str:
    """The real path of a file, or the name as it is where no file has it.

    A notebook cell keeps its text under a name in the temporary folder, which macOS reaches through a link."""
    path = Path(file)
    return str(path.resolve()) if path.exists() else file


def decorators(node: FuncOrClass) -> list[str]:
    """Decorator names, looking through calls: `@requires(...)` is `requires`."""
    names = (d.func if isinstance(d, ast.Call) else d for d in node.decorator_list)
    return [n.id if isinstance(n, ast.Name) else n.attr for n in names if isinstance(n, ast.Name | ast.Attribute)]


def _written(stat: os.stat_result) -> tuple[int, int, int]:
    """What changes when a file is written, and not when it gains a hard link, as a second environment gives it."""
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


_SHIPPED = {str(file): _written(file.stat()) for file in KRN_PACKAGE.rglob("*.py")}


def host_declaration(file: Path, found: FuncOrClass) -> bool:
    """A plain function of the krn package, such as `krn.math.min`, is a declaration: a call dispatches on its module
    and name where it is written, and its body is never inlined, in its own file as much as in an importing one."""
    return in_package(file) and isinstance(found, ast.FunctionDef) and not KERNEL_DECORATORS & set(decorators(found))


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
        """Whether the field folds into the kernel at capture rather than travelling with the launch.

        A bool, a mode (`Literal[0, 1, 2]`, a field whose type lists its values), a number type (`type[F]`) and an
        optional value (`int | None`) fold. In a struct of settings every field folds (`StructDef.folds`); elsewhere
        another field is a runtime value, and an int of them is keyed by value where a constant place reads it.
        """
        match self.annotation:
            case ast.Name(id="bool"):
                return True
            case ast.Subscript(value=ast.Name(id="type" | "Literal" | "L") | ast.Attribute(attr="Literal" | "L")):
                return True
            case ast.BinOp(op=ast.BitOr()):
                return "None" in ast.unparse(self.annotation)
        return False

    @property
    def is_bool(self) -> bool:
        """Whether a bool field, which takes a bool and no number."""
        return isinstance(self.annotation, ast.Name) and self.annotation.id == "bool"

    @property
    def is_float(self) -> bool:
        """Whether a float field, which takes a float or an int a float holds exactly."""
        return ast.unparse(self.annotation) in ("float", "float | None")


@node
class StructDef:
    name: str
    type_params: tuple[str, ...]
    fields: tuple[FieldDef, ...]
    methods: dict[str, ast.FunctionDef]
    module: Module
    span: Span
    base: StructDef | None = None
    own: tuple[ast.FunctionDef, ...] = ()

    def folds(self, field: FieldDef) -> bool:
        """Whether `field` folds into the kernel at capture: a mode of its own (`FieldDef.is_const`), or any field of a
        struct that holds settings only, numbers and number types, since such a struct configures a kernel rather than
        carrying its data (`holds_settings` in `frontend/records.py` decides the same at launch)."""
        settings = all(
            f.is_const or (isinstance(f.annotation, ast.Name) and f.annotation.id in ("int", "float"))
            for f in self.fields
        )
        return field.is_const or settings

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


PARSED: BoundedMap[tuple[Path, str], Module] = BoundedMap(PARSED_MODULES)
UNCHANGED: BoundedMap[str, tuple[tuple[int, int, int, int], Module]] = BoundedMap(PARSED_MODULES)
SETTLED_NS = 2_000_000_000
_CAPTURE_READS: ContextVar[dict[Path, Module | None] | None] = ContextVar("capture_source_reads", default=None)


@contextmanager
def capture_sources() -> Generator[None]:
    """Read each source file once during a capture. A later capture checks the filesystem again."""
    with _CAPTURE_READS.set({}):
        yield


def _text(path: Path) -> tuple[Path, str] | None:
    """The name and text of the source at `path`: a file's bytes under its resolved name, else the lines a notebook cell
    or `exec` registered with linecache under that name, which keeps its own name. None when neither has the text."""
    try:
        return path.resolve(strict=True), path.read_text()
    except OSError:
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
        self.digest = hashlib.sha256(text.encode()).hexdigest()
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
        self.bound: dict[str, Sketch] = {}
        self.bound_files: tuple[str, ...] = ()
        self.namespace: Mapping[str, Sketch] = {}
        self.variables = frozenset(name for n in self.tree.body for name in _assigned(n))
        self.constants = self._constants()
        self._resolved: dict[str, Sketch] | None = None
        self._type_only: dict[str, ast.ImportFrom] = {
            (a.asname or a.name): n for n in checked if isinstance(n, ast.ImportFrom) for a in n.names
        }
        self._expanding: list[str] = []
        self._set_typed: dict[ast.FunctionDef, ast.FunctionDef] = {}

    @cached_property
    def absolute_imports(self) -> tuple[str, ...]:
        """The dotted names this text imports absolutely, anywhere in it, each one a module it may name. A `from a
        import b` gives `a` and `a.b`."""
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
    def _binds[V](value: V) -> bool:
        """Whether a kernel names a namespace value by value: a krn object, kernel, function or struct."""
        return (
            _belongs_to_krn(value)
            or isinstance(value, kernels.Kernel | FunctionType)
            or (isinstance(value, type) and is_dataclass(value))
        )

    @staticmethod
    def _is_number(written: ast.expr) -> bool:
        """Whether an expression is a number literal, with or without a sign."""
        match written:
            case ast.Constant(value=int() | float() as value):
                return not isinstance(value, bool)
            case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=ast.Constant(value=int() | float() as value)):
                return not isinstance(value, bool)
        return False

    @staticmethod
    def _user_file[V](value: V) -> str | None:
        """The file of a user's struct, kernel or function, or None for a krn object, whose source is krn."""
        if _belongs_to_krn(value):
            return None
        source = value.fn if isinstance(value, kernels.Kernel) else value
        return _source_file(source) if isinstance(source, type | FunctionType) else None

    def _constants(self) -> dict[str, ast.expr]:
        """The module constants a kernel may read, each with the expression that writes it."""
        bound = Counter(name for statement in self.tree.body for name in _assigned(statement))
        found: dict[str, ast.expr] = {}
        for statement in self.tree.body:
            if not isinstance(statement, ast.Assign | ast.AnnAssign) or statement.value is None:
                continue
            value, names = statement.value, _assigned(statement)
            if len(names) == 1 and bound[names[0]] == 1 and self._is_table(value):
                found[names[0]] = value
        return found

    def _is_table(self, value: ast.expr) -> bool:
        """Whether `value` writes a number, or a tuple of them, nested to any depth."""
        if isinstance(value, ast.Tuple):
            return bool(value.elts) and all(map(self._is_table, value.elts))
        return self._is_number(value)

    def imported_constant(self, name: str) -> ast.expr | None:
        """The literal of a constant this file imports from a sibling module, or None."""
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
            if item.module == "typing" and not item.level:
                for alias in item.names:
                    if alias.name == "Literal":
                        found[alias.asname or alias.name] = cast(Sketch, Literal)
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
        """The parsed module at this path, consistent across lookups in a single capture."""
        reads = _CAPTURE_READS.get()
        if reads is None:
            return cls._from_file(path)
        if path not in reads:
            reads[path] = cls._from_file(path)
        return reads[path]

    @classmethod
    def _from_file(cls, path: Path) -> Module | None:
        """The module at `path` as its text is now, or None when neither the file nor linecache has the text. A parse is
        reused while the text is unchanged, so an edit made in a running process reaches the next capture. A file is not
        read again while its inode, size and times are those of its last read, when that read found it `SETTLED_NS`
        old: an edit moves the times, and one in the same clock tick as a read is why a young file is always read."""
        try:
            stat = path.stat()
        except OSError:
            stamp = None
        else:
            if _SHIPPED.get(str(path), written := _written(stat)) != written:
                raise CaptureError(
                    Span(str(path), 1, 1), f"`{path}` is part of krn and was edited after krn was imported: restart"
                )
            stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if (kept := UNCHANGED.get(str(path))) is not None and kept[0] == stamp:
                return kept[1]
        if (found := _text(path)) is None:
            return None
        name, text = found
        key = (name, hashlib.sha256(text.encode()).hexdigest())
        if (module := PARSED.get(key)) is None:
            module = PARSED.setdefault(key, cls(name, text))
        if stamp is not None and max(stamp[2:]) < time.time_ns() - SETTLED_NS:
            UNCHANGED[str(path)] = (stamp, module)
        return module

    def span(self, node: ast.AST) -> Span:
        return Span.of(self.file, node)

    def lookup(self, name: str) -> tuple[Module, FuncOrClass] | None:
        """The definition `name` reaches from this file.

        A struct declared in any file stands for a name this file leaves free, never for one of its own type aliases."""
        if name in self.defs:
            found = self.defs[name]
            return None if host_declaration(Path(self.file), found) else (self, found)
        if name in self.imports:
            file, original = self.imports[name]
            sibling = Module.find(file)
            return sibling.lookup(original) if sibling is not None else None
        value = self.known(name) or (None if name in self.aliases else declared_struct(name))
        if isinstance(value, FunctionType):
            file = _source_file(value)
            module = Module.find(Path(file)) if file is not None else None
            if module is not None:
                module.bind(value.__globals__)
                found = module.lookup(value.__name__)
                if found and KERNEL_DECORATORS & set(decorators(found[1])):
                    return found
        if isinstance(value, type) and is_dataclass(value):
            file = _source_file(value)
            module = Module.find(Path(file)) if file is not None else None
            if module is not None:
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
        """The checked definition `fn` of the kernel `name`, which this module holds."""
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
        struct's own override."""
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
        if tag := storage_tag(node.name):
            marked = next((f for f in own_fields if f.name == tag), None)
            if marked is not None:
                match marked.annotation:
                    case ast.Subscript(value=ast.Name(id="type"), slice=ast.Name(id=param)) if parameters[-1:] == (
                        param,
                    ):
                        parameters = parameters[:-1]
                        own_fields = tuple(f for f in own_fields if f is not marked)
                    case _:
                        raise CaptureError(marked.span, "storage tag must hold the final type parameter")
        declared = {field.name for field in base.fields} if base is not None else set()
        for field in own_fields:
            if field.name in declared:
                raise CaptureError(
                    field.span,
                    f"field {field.name} of {node.name} is already declared by a base or earlier in the class: a "
                    "struct declares each field once, and a subclass adds fields rather than redeclaring them",
                )
            declared.add(field.name)
        own = tuple(
            n
            for n in node.body
            if isinstance(n, ast.FunctionDef)
            and "overload" not in decorators(n)
            and not (storage_axes(node.name) and "classmethod" in decorators(n))
        )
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
        """Every name the text reads or writes, found once."""
        return frozenset(node.id for node in ast.walk(self.tree) if isinstance(node, ast.Name))

    def bind(self, namespace: Mapping[str, Sketch]) -> None:
        """Name, by value from the namespace of the kernel that reads this text, the krn objects, structs and kernels
        that the text uses but neither defines nor imports."""
        used = self.read_names
        own = self.defs.keys() | self.imports.keys() | self.names.keys() | self.aliases.keys() | self._type_only.keys()
        bound = {name: namespace[name] for name in used - own if name in namespace and self._binds(namespace[name])}
        self.namespace = namespace
        self.bound = bound
        self.bound_files = tuple(sorted({file for value in self.bound.values() if (file := self._user_file(value))}))

    def sketch(self, node: ast.expr) -> Sketch | None:
        """What a name or a dotted name refers to in `krn` through this file's imports, or None."""
        match node:
            case ast.Name(id=name):
                return self.known(name)
            case ast.Attribute(value=base, attr=attr) if (head := self.sketch(base)) is not None:
                return plain(getattr(head, attr, None))
        return None

    def set_typed(self, fn: ast.FunctionDef) -> ast.FunctionDef:
        """`fn` with each number set in an annotation read as a type parameter of that parameter alone.
        The parameter is bound to the set: `row: T.Integer` takes any integer and `x: Matrix[T.fp]` a matrix of any
        float, each parameter its own type. A set inside a tuple, a callable or a union is left as written."""
        if (typed := self._set_typed.get(fn)) is None:
            added: list[ast.type_param] = []
            arguments = copy.copy(fn.args)
            arguments.posonlyargs = [self._set_argument(arg, added) for arg in fn.args.posonlyargs]
            arguments.args = [self._set_argument(arg, added) for arg in fn.args.args]
            arguments.kwonlyargs = [self._set_argument(arg, added) for arg in fn.args.kwonlyargs]
            if fn.args.vararg is not None:
                arguments.vararg = self._set_argument(fn.args.vararg, added)
            typed = fn
            if added:
                typed = copy.copy(fn)
                typed.args, typed.type_params = arguments, [*fn.type_params, *added]
            self._set_typed[fn] = typed
        return typed

    def _set_argument(self, arg: ast.arg, added: list[ast.type_param]) -> ast.arg:
        """The parameter typed by a new type parameter of `added`, or as it is.
        It is retyped where its annotation, or the element type of its tensor, tile or storage annotation, is a number
        set."""
        match arg.annotation:
            case ast.Subscript(value=ast.Name(id=head) | ast.Attribute(attr=head), slice=inner) if (
                head not in OPEN_HEADS
            ):
                written = slice_args(inner)[0]
            case ast.Name() | ast.Attribute() as written:
                pass
            case _:
                return arg
        if not self.number_set(written):
            return arg
        name = ast.copy_location(ast.Name(id=f"{ANONYMOUS}{arg.arg}", ctx=ast.Load()), written)
        added.append(ast.copy_location(ast.TypeVar(name=name.id, bound=written), written))
        annotation: ast.expr = name
        if isinstance(arg.annotation, ast.Subscript):
            annotation, inner = copy.copy(arg.annotation), arg.annotation.slice
            annotation.slice = (
                ast.copy_location(ast.Tuple(elts=[name, *inner.elts[1:]], ctx=ast.Load()), inner)
                if isinstance(inner, ast.Tuple)
                else name
            )
        return ast.copy_location(ast.arg(arg=arg.arg, annotation=annotation), arg)

    def number_set(self, node: ast.expr) -> bool:
        """Whether an annotation names a set of number types (`T.Integer`, `T.fp`, `T.Scalar`), not one type."""
        found = self.sketch(node)
        members = get_args(found) if isinstance(found, UnionType) else (found,)
        return all(isinstance(m, type) and issubclass(m, Scalar) and not is_sketch_type(m) for m in members)

    def evaluate(self, node: ast.expr) -> Sketch | None:
        """A compile-time value built from literals and `krn` names only: `T.fp.emax(8)`, `T.uint[T.L[3]]`."""
        for part in ast.walk(node):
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
                for part in ast.walk(parsed):
                    ast.copy_location(part, node)
                return self.resolve(parsed, types)
            case ast.Name(id=name) if types and name in types:
                return types[name]
            case ast.Name(id=name) if name in PY_NAMES:
                return PY_NAMES[name]
            case ast.BinOp(left=left, op=ast.BitOr(), right=ast.Constant(value=None)):
                return self.resolve(left, types)
            case ast.BinOp(left=left, op=ast.BitOr(), right=right) if self.python_number(right) or self.python_number(
                left
            ):
                typed = left if self.python_number(right) else right
                return self.resolve(typed, types)
            case ast.Name() | ast.Attribute() if getattr(self.sketch(node), "__name__", None) == "Idx":
                return PY_INT
            case ast.Subscript(value=head, slice=ast.Name(id=part)) if (
                types and part in types and (self.sketch(head) is cfp)
            ):
                return self.complex_over(types[part], node)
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
                if kind == "Tensor" and len(args) > 2:
                    raise CaptureError(self.span(node), f"{ast.unparse(node)} requires declared storage, got dense")
                match kind:
                    case "Const":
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

    def storage_arguments(
        self, arg: ast.arg, definition: StructDef, tag: type | None
    ) -> tuple[ast.expr | None, list[ast.expr]]:
        """Separate a logical tensor element from the storage class's numeric parameters."""
        annotation = arg.annotation
        if annotation is None:
            return None, []
        args = slice_args(annotation.slice) if isinstance(annotation, ast.Subscript) else []
        head = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        kind = getattr(self.sketch(head), "__name__", None)
        axes = storage_axes(definition.name)
        element = None
        if kind == "Tensor" and len(args) == 3:
            element, _, declared = args
            rank = self.rank(args, annotation)
            if not axes or rank != len(axes):
                raise CaptureError(
                    self.span(arg),
                    f"{arg.arg} declares rank {rank}, got {definition.name} with {len(axes)} storage axes",
                )
            args = slice_args(declared.slice) if isinstance(declared, ast.Subscript) else []
            head = declared.value if isinstance(declared, ast.Subscript) else declared
        elif axes and kind in ("Tensor", *TENSOR_RANKS):
            raise CaptureError(self.span(arg), f"{arg.arg} declares dense storage, got {definition.name}")
        if axes:
            name = getattr(self.sketch(head), "__name__", None) or ast.unparse(head)
            base: StructDef | None = definition
            while base is not None and base.name != name:
                base = base.base
            if base is None:
                raise CaptureError(self.span(arg), f"{arg.arg} requires {name} storage, got {definition.name}")
            if tag and len(args) == len(definition.type_params) + 1:
                if self.sketch(args[-1]) is not tag:
                    raise CaptureError(
                        self.span(arg), f"{arg.arg} declares {ast.unparse(args[-1])}, got {tag.__name__}"
                    )
                args = args[:-1]
        return element, args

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
        if isinstance(alias.__value__, UnionType):
            raise CaptureError(self.span(node), f"`{ast.unparse(node)}` is a union, which names no one type")
        params = [(p.__name__, from_sketch(p.__default__) if p.has_default() else None) for p in alias.__type_params__]
        bound = self.bind_params(alias.__name__, params, args, types, node)
        element = get_args(alias.__value__)[0]
        kind = get_origin(alias.__value__).__name__
        if element in alias.__type_params__:
            return TensorType(bound[element.__name__], TENSOR_RANKS[kind])
        if element in (fp, Integer):
            raise CaptureError(
                self.span(node),
                f"`{ast.unparse(node)}` is a vector of any width, which a signature cannot name yet: write a type "
                f"parameter such as `def k[F: T.FloatingPoint](x: Vector[F])`",
            )
        dtype = self.complex_dtype(element, node) if get_origin(element) is cfp else from_sketch(element)
        return TensorType(dtype, TENSOR_RANKS[kind])

    def alias_members(self, node: ast.expr) -> list[Resolved] | None:
        """What each member names where an annotation is a `type` alias of a union; None for any other.
        The alias, as `type Scale = Unit | Rms`, is of this file or of the file it is imported from."""
        match node:
            case ast.Name(id=name) if name in self.aliases and self.known(name) is None:
                module, definition = self, self.aliases[name]
            case ast.Name(id=name) if name in self.imports:
                file, original = self.imports[name]
                module = Module.find(file)
                definition = module.aliases.get(original) if module is not None else None
            case ast.Name() | ast.Attribute() if isinstance(found := self.sketch(node), TypeAliasType):
                file = sys.modules[found.__module__].__file__
                module = Module.find(Path(file)) if file is not None else None
                definition = module.aliases.get(found.__name__) if module is not None else None
            case _:
                return None
        members = [definition.value] if module is not None and definition is not None else []
        while any(isinstance(m, ast.BinOp) and isinstance(m.op, ast.BitOr) for m in members):
            members = [
                part
                for m in members
                for part in ((m.left, m.right) if isinstance(m, ast.BinOp) and isinstance(m.op, ast.BitOr) else (m,))
            ]
        return [module.resolve(member) for member in members] if len(members) > 1 and module is not None else None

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
        return self.complex_over(from_sketch(get_args(found)[0]), node)

    def complex_over(self, part: Dtype, node: ast.expr) -> Dtype:
        """The complex type whose 2 parts are `part`, refused by name when that width has none."""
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
