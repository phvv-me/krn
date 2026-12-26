"""
The minimizer: a version file reduced to the texts its size is measured on, in the language its suffix names.

A Python file loses its comments, docstrings and spare whitespace, and each name the code defines (functions, classes,
parameters, locals, fields) is renamed to a short canonical name in order of first appearance. Library names, keywords,
literals, attributes of library values and annotations stay, so naming style never decides a comparison. Its
implementation excludes the module docstring and functions marked `setup` or `preparation`. Its kernel includes
functions marked `kernel` or, by default, all remaining top-level functions.

A Mojo or Julia file keeps every name, since its names are its own, and loses its comments, docstrings, blank lines and
spare whitespace. Its implementation is the whole file, because the test and driver glue of such a version lives in its
host and never in the file. Its kernel is the top-level functions the file launches, named in `enqueue_function[...]`
for Mojo and in `launch(...)` for Julia.
"""

import ast
import io
import itertools
import re
import string
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pygments.lexer import Lexer
from pygments.lexers.julia import JuliaLexer
from pygments.lexers.mojo import MojoLexer
from pygments.lexers.python import PythonLexer
from pygments.token import Comment, Keyword, Name, Punctuation, String, Whitespace, _TokenType

from ._values import node, value

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

WORD = re.compile(r"\w")
OPENERS = "([{"
CLOSERS = ")]}"
BRACKET_CHARS = frozenset(OPENERS + CLOSERS)
CONVENTIONS = frozenset({"self", "cls"})
ASSIGNMENTS = frozenset({"=", ":=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", "&=", "|=", "^=", "<<=", ">>="})
TARGET_PUNCTUATION = frozenset({",", "(", ")", "*"})
PARAMETER_SEPARATORS = frozenset({",", ";", "*", "**", "/"})
LOOP_STOPS = frozenset({"in", "=", "∈"})
DEFINERS = {"def": "([", "class": "["}
IMPORTS = frozenset({"import", "from"})
COLON_BINDERS = frozenset({"lambda"})
WORDS = frozenset(DEFINERS) | IMPORTS | COLON_BINDERS | {"as", "for", "in"}


@node
class Token:
    """A code token with its line, or a line break, whose text is a newline."""

    line: int
    ttype: _TokenType
    text: str

    @property
    def newline(self) -> bool:
        return self.ttype is Whitespace


@node
class _Brackets:
    """Where each opener closes, and how many brackets are open before each token."""

    closes: dict[int, int]
    depths: list[int]


@dataclass(slots=True)
class _Frame:
    """An open bracket. A header's brackets bind their parameters, and no other bracket binds."""

    header: bool
    expect: bool = False


@node
class _Bindings:
    """The names a file binds, and the token indices of its import and keyword-argument names."""

    defined: frozenset[str]
    fields: frozenset[str]
    imported: frozenset[int]
    keyword_args: frozenset[int]


def _stream(tokens: Iterable[tuple[_TokenType, str]]) -> list[Token]:
    """
    The code tokens of a file, with a line break wherever whitespace or a comment had one. Each bracket is split out
    of the punctuation beside it, and a keyword the lexer calls a name is a keyword.
    """
    found: list[Token] = []
    line = 1
    for ttype, text in tokens:
        if ttype in Comment or ttype is String.Doc or not text.strip():
            if "\n" in text:
                found.append(Token(line, Whitespace, "\n"))
        elif ttype in Name and text in WORDS:
            found.append(Token(line, Keyword, text))
        elif ttype in Punctuation and len(text) > 1 and BRACKET_CHARS & set(text):
            found.extend(Token(line, Punctuation, char) for char in text)
        else:
            found.append(Token(line, ttype, text))
        line += text.count("\n")
    return found


def _brackets(tokens: list[Token]) -> _Brackets:
    closes: dict[int, int] = {}
    depths: list[int] = []
    stack: list[int] = []
    for i, token in enumerate(tokens):
        depths.append(len(stack))
        if token.ttype in Punctuation:
            for char in token.text:
                if char in OPENERS:
                    stack.append(i)
                elif char in CLOSERS and stack:
                    closes[stack.pop()] = i
    return _Brackets(closes, depths)


def _is_brackets(token: Token) -> bool:
    return token.ttype in Punctuation and set(token.text) <= BRACKET_CHARS


def _is_identifier(token: Token) -> bool:
    return (
        (token.ttype in Name or token.ttype is Keyword.Type)
        and token.ttype is not Name.Decorator
        and token.text.isidentifier()
    )


def _is_attribute(tokens: list[Token], i: int) -> bool:
    return i > 0 and tokens[i - 1].text == "."


class _Binder:
    """
    One pass over a file's tokens that finds the names it binds: definitions, parameters, assignment and loop
    targets, fields, and the names an import or a keyword argument uses.
    """

    def __init__(self, tokens: list[Token], brackets: _Brackets) -> None:
        self.tokens = tokens
        self.closes = brackets.closes
        self.opens = {closer: opener for opener, closer in brackets.closes.items()}
        self.frames: list[_Frame] = []
        self.allowed = ""
        self.header_brackets = ""
        self.definer: str | None = None
        self.aliasing = False
        self.looping = False
        self.colon_bound = False
        self.statement_start = True
        self.importing = False
        self.decorated = False
        self.defined: set[str] = set()
        self.fields: set[str] = set()
        self.imported: set[int] = set()
        self.keyword_args: set[int] = set()

    def run(self) -> _Bindings:
        for i, token in enumerate(self.tokens):
            if token.newline or (token.text == ";" and not self.frames):
                self._line_end()
                continue
            if _is_brackets(token):
                self._bracket_text(token.text)
            else:
                self._token(i, token)
            self.statement_start = False
        return _Bindings(
            frozenset(self.defined),
            frozenset(self.fields),
            frozenset(self.imported),
            frozenset(self.keyword_args),
        )

    def _line_end(self) -> None:
        self.definer = None
        self.aliasing = False
        if self.frames:
            return
        self.statement_start = True
        self.importing = self.decorated = self.looping = self.colon_bound = False

    def _bracket_text(self, text: str) -> None:
        for char in text:
            if char in OPENERS:
                header = char in self.header_brackets
                self.frames.append(_Frame(header, expect=header))
                self.header_brackets = ""
            elif self.frames and self.frames.pop().header:
                self.header_brackets = self.allowed

    def _open_header(self, brackets: str) -> None:
        self.allowed = brackets
        self.header_brackets = brackets

    def _token(self, i: int, token: Token) -> None:
        text = token.text
        if token.ttype is Name.Decorator and not self.frames:
            self.decorated = True
        named = _is_identifier(token) and not _is_attribute(self.tokens, i)
        definer, self.definer = self.definer, None
        aliasing, self.aliasing = self.aliasing, False
        self.header_brackets = ""
        frame = self.frames[-1] if self.frames else None
        if self.importing:
            if _is_identifier(token):
                self.imported.add(i)
            return
        if frame is not None and frame.header:
            if named and frame.expect and not _is_identifier(self.tokens[i + 1]):
                self.defined.add(text)
            frame.expect = text in PARAMETER_SEPARATORS
            return
        if self.looping and text in LOOP_STOPS:
            self.looping = False
            return
        if named and (self.looping or self.colon_bound or definer is not None or aliasing):
            self.defined.add(text)
            if definer is not None:
                self._open_header(definer)
            return
        if self.colon_bound and text == ":":
            self.colon_bound = False
            return
        if text in DEFINERS:
            self.definer = DEFINERS[text]
        elif text in IMPORTS and self.statement_start:
            self.importing = True
        elif text == "for":
            self.looping = True
        elif text == "as":
            self.aliasing = True
        elif text in COLON_BINDERS:
            self.colon_bound = True
        if named and not self.frames and self.statement_start:
            self._statement_head(i)
        if text in ASSIGNMENTS and not self.frames and not self.decorated:
            self._assign(i)
        if named and self._text(i + 1) == "=" and (self.frames or self.decorated):
            self.keyword_args.add(i)

    def _statement_head(self, i: int) -> None:
        """Binds a statement's first name when it is annotated or is a call an `=` defines."""
        text = self.tokens[i].text
        if self._text(i + 1) == ":":
            self.defined.add(text)
            self.fields.add(text)
        elif self._text(i + 1) == "(" and self._is_short_function(i + 1):
            self.defined.add(text)
            self._open_header("(")

    def _is_short_function(self, opener: int) -> bool:
        closer = self.closes.get(opener)
        return closer is not None and self._text(closer + 1) == "="

    def _assign(self, i: int) -> None:
        """The names an assignment binds: a run of names and commas before its operator."""
        if self._text(i - 1) == ")" and self._is_call_head(i - 1):
            return
        run: list[int] = []
        j = i - 1
        while j >= 0 and (self.tokens[j].text in TARGET_PUNCTUATION or _is_identifier(self.tokens[j])):
            run.append(j)
            j -= 1
        if self._text(j) == ":":
            return
        if self._text(j) == ".":
            if self._text(j - 1) == "self" and len(run) == 1:
                self.defined.add(self.tokens[run[0]].text)
                self.fields.add(self.tokens[run[0]].text)
            return
        for k in run:
            if _is_identifier(self.tokens[k]) and self._text(k + 1) not in {"(", "[", "."}:
                self.defined.add(self.tokens[k].text)

    def _is_call_head(self, closer: int) -> bool:
        opener = self.opens.get(closer)
        return opener is not None and opener > 0 and _is_identifier(self.tokens[opener - 1])

    def _text(self, j: int) -> str:
        return self.tokens[j].text if 0 <= j < len(self.tokens) else ""


def _renamed(tokens: list[Token], i: int, found: _Bindings) -> bool:
    """Whether a token spells a name the code defines or a field it declares."""
    token = tokens[i]
    if not _is_identifier(token) or i in found.imported:
        return False
    if _is_attribute(tokens, i):
        receiver = tokens[i - 2].text if i >= 2 else ""
        return token.text in found.fields and (receiver in found.defined or receiver == "self")
    return token.text in found.defined and not _convention(token.text) and i not in found.keyword_args


def _convention(text: str) -> bool:
    """`self` and the dunder protocol names, which a reader knows by convention."""
    return text in CONVENTIONS or (text.startswith("__") and text.endswith("__"))


def _sequence() -> Iterator[str]:
    for size in itertools.count(1):
        for letters in itertools.product(string.ascii_lowercase, repeat=size):
            yield "".join(letters)


def _canonical(tokens: list[Token], renamed: list[bool]) -> dict[str, str]:
    """Each renamed name's canonical name: the next short name no kept token already spells."""
    reserved = {token.text for token, kept in zip(tokens, renamed, strict=True) if not kept}
    fresh = (name for name in _sequence() if name not in reserved)
    names: dict[str, str] = {}
    for token, kept in zip(tokens, renamed, strict=True):
        if kept and token.text not in names:
            names[token.text] = next(fresh)
    return names


def _joins(left: str, right: str) -> bool:
    return bool(WORD.fullmatch(left[-1:]) and WORD.fullmatch(right[:1]))


class Minimizer:
    """
    A Python file's code tokens, the names each one renames and the canonical name of each. The names are those of the
    whole file, so any set of its lines is minimized the way the file is.
    """

    def __init__(self, text: str) -> None:
        self.tokens = _stream(PythonLexer().get_tokens(text))
        brackets = _brackets(self.tokens)
        self.depths = brackets.depths
        found = _Binder(self.tokens, brackets).run()
        self.renamed = [_renamed(self.tokens, i, found) for i in range(len(self.tokens))]
        self.canonical = _canonical(self.tokens, self.renamed)

    def text(self, lines: frozenset[int] | None = None) -> str:
        """The minimized text of `lines`, or of the whole file when None: one line per statement."""
        parts: list[str] = []
        for i, token in enumerate(self.tokens):
            if lines is not None and token.line not in lines:
                continue
            if token.newline:
                if not self.depths[i] and parts and parts[-1] != "\n":
                    parts.append("\n")
                continue
            word = self.canonical[token.text] if self.renamed[i] else token.text
            if parts and _joins(parts[-1], word):
                parts.append(" ")
            parts.append(word)
        return "".join(parts).strip()


type _Function = ast.FunctionDef | ast.AsyncFunctionDef
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_STRUCTURE = frozenset(
    {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
)


@value
class Reduced:
    """A version file's implementation and kernel as minimized text, and the lexical tokens of its implementation."""

    implementation: str
    kernel: str
    lexical: int
    cyclomatic_kernel: int | None = None
    cyclomatic_implementation: int | None = None


@node
class Dialect:
    """A language a version file is minimized in: its Pygments lexer, the keyword that opens a top-level function, and
    the launch of a kernel, a call of `launcher` whose first argument after `opener` names the kernel."""

    lexer: type[Lexer]
    defines: str
    launcher: str
    opener: str


DIALECTS: dict[str, Dialect] = {
    ".jl": Dialect(lexer=JuliaLexer, defines="function", launcher="launch", opener="("),
    ".mojo": Dialect(lexer=MojoLexer, defines="def", launcher="enqueue_function", opener="["),
}


def reduce(path: Path) -> Reduced:
    """The implementation and kernel of a version file as minimized text, by its suffix: see the module docstring."""
    source = path.read_text()
    source += "".join(_shared(path, source))
    if path.suffix == ".py":
        return _python(source)
    return _foreign(source, DIALECTS[path.suffix])


def _shared(path: Path, source: str) -> list[str]:
    """The text of each shared module a version imports (`from <module> import`, or Julia's `share("<module>")`), from
    `common/<language>` beside the example folders: a version is its file and what it shares with the others of its
    language, so its size counts both."""
    modules = sorted((path.parent.parent / "common" / path.suffix[1:]).glob(f"*{path.suffix}"))
    imported = r'^from (?:tests\.bench\.common\.py\.)?{0} import |^share\(.*"{0}"'
    return ["\n" + module.read_text() for module in modules if re.search(imported.format(module.stem), source, re.M)]


def _python(source: str) -> Reduced:
    tree = ast.parse(source)
    implementation, kernel = _selections(source, tree)
    minimizer = Minimizer(source)
    text = minimizer.text(implementation)
    return Reduced(
        implementation=text,
        kernel=minimizer.text(kernel),
        lexical=_lexical(text),
        cyclomatic_kernel=_complexity(tree, kernel),
        cyclomatic_implementation=_complexity(tree, implementation),
    )


def _complexity(tree: ast.Module, selected: frozenset[int]) -> int | None:
    """Sum Python control-flow paths over selected callables. Missing bodies remain unscored."""
    paths = 0
    for item in ast.walk(tree):
        if getattr(item, "lineno", None) not in selected:
            continue
        if isinstance(
            item,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Lambda,
                ast.If,
                ast.IfExp,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
            ),
        ):
            paths += 1
        elif isinstance(item, ast.BoolOp):
            paths += len(item.values) - 1
        elif isinstance(item, ast.Match):
            paths += sum(
                case.guard is not None or not isinstance(case.pattern, ast.MatchAs) or case.pattern.pattern is not None
                for case in item.cases
            )
        elif isinstance(item, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            paths += sum(1 + len(gen.ifs) for gen in item.generators)
    return paths or None


def _selections(source: str, tree: ast.Module) -> tuple[frozenset[int], frozenset[int]]:
    """The line numbers of the implementation and of the kernel."""
    functions = [statement for statement in tree.body if isinstance(statement, _FUNCTIONS)]
    setups = [
        statement for statement in functions if _decorated(statement, "setup") or _decorated(statement, "preparation")
    ]
    kernels = [statement for statement in functions if _decorated(statement, "kernel")] or [
        statement for statement in functions if statement not in setups
    ]
    everything = frozenset(range(1, source.count("\n") + 2))
    return everything - _lines([*setups, *_docstring(tree)]), _lines(kernels)


def _decorated(function: _Function, name: str) -> bool:
    return any(_decorator_name(decorator) == name for decorator in function.decorator_list)


def _decorator_name(decorator: ast.expr) -> str:
    """The last name of a decorator: `kernel` for `@kernel`, `@krn.kernel` and `@kernel(...)`."""
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    match target:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return ""


def _docstring(tree: ast.Module) -> list[ast.stmt]:
    match tree.body[:1]:
        case [ast.Expr(value=ast.Constant(value=str()))] as docstring:
            return docstring
        case _:
            return []


def _lines(statements: Iterable[ast.stmt]) -> frozenset[int]:
    return frozenset(line for statement in statements for line in _span(statement))


def _span(statement: ast.stmt) -> range:
    """The lines a statement occupies, its decorators included."""
    decorators = statement.decorator_list if isinstance(statement, _FUNCTIONS) else []
    first = min([statement.lineno, *(decorator.lineno for decorator in decorators)])
    return range(first, (statement.end_lineno or statement.lineno) + 1)


def _lexical(text: str) -> int:
    """The Python tokens of a minimized text, without its line and block structure."""
    return sum(token.type not in _STRUCTURE for token in tokenize.generate_tokens(io.StringIO(text).readline))


def _foreign(source: str, dialect: Dialect) -> Reduced:
    minimizer = Foreign(source, dialect)
    return Reduced(
        implementation=minimizer.text(),
        kernel=minimizer.text(minimizer.kernel()),
        lexical=minimizer.lexical(),
    )


class Foreign:
    """A version file in Mojo or Julia, lexed by its dialect: comments, docstrings and blank lines go, whitespace is
    normalized, and every name keeps its spelling."""

    def __init__(self, source: str, dialect: Dialect) -> None:
        self.dialect = dialect
        self.tokens = _stream(dialect.lexer().get_tokens(source))
        self.functions = _functions(source, dialect.defines)

    def text(self, lines: frozenset[int] | None = None) -> str:
        """The minimized text of `lines`, or of the whole file when None: one line per source line that holds code."""
        rows: dict[int, list[str]] = {}
        for token in self.tokens:
            if not token.newline and (lines is None or token.line in lines):
                rows.setdefault(token.line, []).append(token.text)
        return "\n".join(_spaced(words) for words in rows.values())

    def kernel(self) -> frozenset[int]:
        """The lines of the top-level functions the file launches: the first argument of each launcher call."""
        texts = [token.text for token in self.tokens if not token.newline]
        launched = {
            texts[i + 2]
            for i in range(len(texts) - 2)
            if texts[i] == self.dialect.launcher and texts[i + 1] == self.dialect.opener
        }
        return frozenset().union(*(self.functions.get(name, frozenset()) for name in launched))

    def lexical(self) -> int:
        return sum(not token.newline for token in self.tokens)


def _functions(source: str, defines: str) -> dict[str, frozenset[int]]:
    """The lines of each top-level function, from its definition to the line before the next statement that starts at
    column zero. A Julia `end` at column zero still closes its function, so it starts no statement."""
    lines = source.splitlines()
    starts = [i for i, line in enumerate(lines) if line[:1] not in ("", " ", "\t", "#") and line.rstrip() != "end"]
    functions: dict[str, frozenset[int]] = {}
    for position, start in enumerate(starts):
        if (match := re.match(rf"{defines} ([\w!]+)", lines[start])) is not None:
            end = starts[position + 1] if position + 1 < len(starts) else len(lines)
            functions[match.group(1)] = frozenset(range(start + 1, end + 1))
    return functions


def _spaced(words: Iterable[str]) -> str:
    """The words, joined by a space only where two of them would otherwise read as one word."""
    text = ""
    for word in words:
        text += (" " if _joins(text, word) else "") + word
    return text
