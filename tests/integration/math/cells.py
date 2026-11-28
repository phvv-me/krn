"""The cells of the math table: a function of `krn.math`, a number type, and the generated kernel that runs the pair.

A parameter of the function is one of 4 things, read from its annotation: a value of the type under test, a value of
a type the function fixes (`ldexp` takes an `i32` exponent), a Python `int` that capture reads as a constant, or a
Python `float`. The kernel takes a vector for each of the first 2 and a number for each of the others, and stores each
result to a vector of the type capture gives it, so a function that returns a flag, a count or a pair needs no table.
"""

import ast
import hashlib
import importlib.util
import inspect
import re
import sys
from annotationlib import Format
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from functools import cached_property
from pathlib import Path
from types import ModuleType

import numpy as np

import krn
from krn import math
from krn import types as T
from krn._internals.forms import underlying
from krn._internals.operation import methods, registered, selection_of
from krn.backends import Lowered
from krn.compiler.api import Kernel
from krn.compiler.artifacts import lowered
from krn.debug import capture
from krn.errors import CaptureError, MethodNotImplemented, TargetError

from .constants import BYTES, FLOATS, NARROW, NUMPY, RESULT

PACKED = ("i8x4", "u8x4", "i16x2", "u16x2", "f16x2", "bf16x2")  # words a function may fix a parameter to
GENERIC = frozenset({"Scalar", "Ordered", "Integer", "FloatingPoint", "Float", "cfp"})
CONTAINERS = frozenset({"Tile", "Tensor", "Rank", "Vector", "Matrix", "float", "int", "bool", "None"})
CALLED_FROM = ", called from "  # what the compiler appends to a reason: the file and line of the call
SELECTOR, NUMBER = 3, 1.5  # the Python integer and the Python float a cell passes
MODES: dict[type, tuple[str, ...]] = {  # the constants of `krn.types` a mode is measured with, a cell each
    T.Rounding: ("rd", "ru", "rz"),
    T.Class: ("nan", "inf", "finite", "normal", "subnormal", "zero", "negative", "positive"),
}
# where a debug record of the lowered text points: a line of a source file, and the folder the file is in
LOCATION = re.compile(r"\b(line|column|scopeLine)\b: \d+")
FOLDER = re.compile(r'filename: "[^"]*?([^"/]*)", directory: "[^"]*"')
RESULT_TYPES: dict[tuple[str, str, str], tuple[str, ...]] = {}  # function, type and target, then each result's type


def hosted(values: np.ndarray, dtype: type[np.generic] | np.dtype) -> np.ndarray:
    """Complex values as an array of a complex host type.

    values: complex128 of shape (n,). The result has shape (n,) and the dtype `dtype`, a NumPy complex type or a
    record of 2 parts, each part rounded to the type of a part."""
    if np.dtype(dtype).names is None:
        return values.astype(dtype)
    records = np.zeros(values.shape, dtype)
    records["real"], records["imag"] = values.real, values.imag
    return records


def paired(values: np.ndarray) -> np.ndarray:
    """A record array of 2 parts as a complex array of the same values.

    values: shape (n,), a record of `real` and `imag`, or any other dtype. The result has shape (n,): complex128
    for a record, and `values` itself for any other array."""
    if values.dtype.names is None:
        return values
    wide = np.zeros(values.shape, np.complex128)
    wide.real, wide.imag = values["real"], values["imag"]
    return wide


class Role(StrEnum):
    """What a parameter of a function takes in a cell."""

    TYPED = auto()  # a value of the type under test
    FIXED = auto()  # a value of a type the function names
    SELECTOR = auto()  # a Python integer, a constant at capture
    NUMBER = auto()  # a Python float


@dataclass(frozen=True)
class Slot:
    """One required parameter: its name in the kernel, its role, and the type name a FIXED one takes."""

    name: str
    role: Role
    fixed: str = ""


class Refused(Exception):
    """A cell the compiler refuses for a target: `reason` is the compiler's own text."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason.split(CALLED_FROM)[0]  # without the path of the generated kernel


@krn.kernel
def copied[E: T.ℂ](x: krn.Vector[E], out: krn.Vector[E]) -> None:
    for i in krn.items(x.shape[0]):
        out[i] = x[i]


@dataclass(frozen=True)
class Signature:
    """How a public name of `krn.math` is called in a cell, or why it has no cell.

    A function with a mode has a cell for each value the table measures: `add_rd` is `math.add(x, y, T.rd)`, and
    `is_nan` is `math.is_(x, T.nan)`. `function` is then the public name and `mode` the constant. A function with
    versions has a cell that names none under its own name and one for each version:
    `tanh_precise` is `math.tanh(x, method="precise")`."""

    name: str
    slots: tuple[Slot, ...] = ()
    results: int = 1
    skipped: str = ""
    function: str = ""
    mode: str = ""

    @classmethod
    def of(cls, name: str) -> Signature:
        """The signature of `math.<name>`, read from its annotations as strings."""
        function = getattr(math, name)
        if not callable(function):
            return cls(name, skipped="a constant")
        try:
            signature = inspect.signature(function, annotation_format=Format.STRING)
        except TypeError, ValueError:
            return cls(name, skipped="no signature to read")
        slots: list[Slot] = []
        for parameter in signature.parameters.values():
            positional = parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            if not positional or parameter.default is not parameter.empty:
                continue
            written = "" if parameter.annotation is parameter.empty else str(parameter.annotation)
            slot = cls._slot(f"a{len(slots)}", written)
            if slot is None:
                return cls(name, skipped=f"a parameter is annotated {written}, which is no scalar of a cell")
            slots.append(slot)
        if not any(slot.role is Role.TYPED for slot in slots):
            return cls(name, skipped="no parameter takes the type under test")
        returned = "" if signature.return_annotation is signature.empty else str(signature.return_annotation)
        return cls(name, tuple(slots), cls._count(returned))

    @classmethod
    def all_of(cls, name: str) -> list[Signature]:
        """The signature of `math.<name>`, and one for each measured value of its mode if it has one.

        A mode with no default leaves only those."""
        plain = cls.of(name)
        function = underlying(getattr(math, name))
        if function is None or plain.skipped or not registered(function):
            return [plain]
        selection = selection_of(function)
        if selection is None:  # a function with versions has a cell for each beyond its default one
            versions = methods(function)
            named = [(f"{name}_{version}", f'method="{version}"') for version in versions]
            return [plain, *(replace(plain, name=cell, function=name, mode=mode) for cell, mode in named)]
        joined = name if name.endswith("_") else f"{name}_"
        moded = [
            replace(plain, name=joined + value, function=name, mode=f"T.{value}") for value in MODES[selection.kind]
        ]
        return moded if selection.default is None else [plain, *moded]

    @staticmethod
    def _slot(name: str, written: str) -> Slot | None:
        """The slot of a parameter annotated `written`, or None where no cell can pass it.

        A name that `krn.types` does not hold is a type parameter of the function, which takes the type under test."""
        if "type[" in written or "Sequence[" in written:  # a type, or coefficients written at the call (`polyval`)
            return None
        if written in ("int", "float"):
            return Slot(name, Role.SELECTOR if written == "int" else Role.NUMBER)
        nodes = [node for node in ast.walk(ast.parse(written or "None", mode="eval")) if isinstance(node, ast.Name)]
        mentioned = [node.id for node in sorted(nodes, key=lambda node: node.col_offset)]  # in the order written
        names = [found for found in mentioned if found not in CONTAINERS]
        fixed = next((known for known in names if known in NUMPY or known in PACKED), "")
        if fixed:
            return Slot(name, Role.FIXED, fixed)
        if all(found in GENERIC or not hasattr(T, found) for found in names):
            return Slot(name, Role.TYPED)
        return None

    @staticmethod
    def _count(returned: str) -> int:
        """How many values a call returns: the length of a tuple annotation, else 1."""
        if not returned.startswith("tuple["):
            return 1
        node = ast.parse(returned, mode="eval").body
        inner = node.slice if isinstance(node, ast.Subscript) else node
        return len(inner.elts) if isinstance(inner, ast.Tuple) else 1


@dataclass(frozen=True)
class Cell:
    """A function in one number type: `label` is a key of `NUMPY`, and `directory` holds the generated kernels."""

    signature: Signature
    label: str
    directory: Path

    def converted(self, device: krn.host.Device, operands: Sequence[np.ndarray]) -> str:
        """The float type the integer operands of the cell convert to on the device, or "" where they do not.

        operands: one array of shape (n,) for each vector parameter, of that parameter's NumPy type. A cell of a
        float or complex type, one the device refuses and one whose first result is no float do not convert."""
        if self.label in FLOATS or self.label in NARROW or self.label[0] in "cq":
            return ""
        try:
            first = self._result_types(device, tuple(operands))[0]
        except Refused, LookupError:  # refused, or a result the probe does not bind: `run` reports it
            return ""
        return first if first in FLOATS else ""

    def operand_types(self) -> tuple[str, ...]:
        """The type name of each vector operand, in the order of the parameters that take a vector."""
        return tuple(
            self.label if slot.role is Role.TYPED else slot.fixed
            for slot in self.signature.slots
            if slot.role in (Role.TYPED, Role.FIXED)
        )

    def key(self, device: krn.host.Device) -> str:
        """The key of the cell on a device: 16 hex digits of a hash of the program the device compiles for it.

        The program is the text the device's backend lowers the cell's kernel to, its compile options, its block size
        and its parameter types. So the key moves with the function's body, with every function the body reaches, and
        with the compiler and the printer, and with nothing else: the folders of the source files and the line
        numbers of the debug records are left out, so a checkout elsewhere has the same keys. A cell the device
        refuses is keyed by its refusal reason, and a cell whose probe binds no result by that failure."""
        operands = tuple(np.zeros(1, self._numpy(name)) for name in self.operand_types())
        try:
            kernel, program = self._program(device, operands)
        except Refused as refusal:
            identity = f"refused: {refusal.reason}"
        except LookupError as error:  # `imag` of a real is the operand's zero, so the probe has no result local
            identity = f"failed: {error!r}"
        else:
            text = FOLDER.sub(r'filename: "\1"', LOCATION.sub(r"\1: 0", program.text))
            identity = repr((text, program.options, program.threads, kernel.abi))
        return hashlib.sha256(identity.encode()).hexdigest()[:16]

    def run(self, device: krn.host.Device, operands: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        """The results of the function over `operands` on a device: one array of shape (n,) a result.

        operands: one array of shape (n,) for each entry of `operand_types`, of that type's NumPy dtype.
        It raises `Refused` where the compiler refuses the cell for the device's target."""
        types = self._result_types(device, operands)
        kernel = vars(self._module(types))["cell"]
        outs = tuple(np.zeros(operands[0].shape[0], self._numpy(name)) for name in types)
        try:
            kernel[device](*self.arguments(operands), *outs)
        except TargetError as error:
            raise Refused(error.reason) from error
        except MethodNotImplemented as error:
            raise Refused(str(error)) from error
        return outs

    def floor(self, device: krn.host.Device, operands: Sequence[np.ndarray]) -> Callable[[], None]:
        """A call that copies the first of `operands`, held on `device`, to a tensor of its type.

        operands: one array of shape (n,) for each entry of `operand_types`, of that type's NumPy dtype.
        It is the launch of the cell with no function in it: the same elements read and written by the same
        loop, so a timing of the cell beside it leaves the function."""
        name = self.operand_types()[0]
        held = self._held(device, name, operands[0])
        out = krn.empty(operands[0].shape[0], dtype=getattr(T, name), device=device)
        bound = copied[device]
        return lambda: bound(held, out)

    def launch(self, device: krn.host.Device, operands: tuple[np.ndarray, ...]) -> Callable[[], None]:
        """A call that runs the cell once over `operands` held on `device`, with its results left there.

        operands: one array of shape (n,) for each entry of `operand_types`, of that type's NumPy dtype.
        Each is copied to the device once, here, so a timing of the call holds no copy to or from the host. The
        kernel is compiled and run once before the call is returned, which raises `Refused` where the compiler
        refuses the cell."""
        types = self._result_types(device, operands)
        bound = vars(self._module(types))["cell"][device]
        named = zip(self.operand_types(), operands, strict=True)
        held = iter([self._held(device, name, operand) for name, operand in named])
        given = [next(held) if isinstance(value, np.ndarray) else value for value in self.arguments(operands)]
        outs = [krn.empty(operands[0].shape[0], dtype=getattr(T, name), device=device) for name in types]

        def call() -> None:
            bound(*given, *outs)

        try:
            call()
        except TargetError as error:
            raise Refused(error.reason) from error
        except MethodNotImplemented as error:
            raise Refused(str(error)) from error
        return call

    @staticmethod
    def _held(device: krn.host.Device, name: str, operand: np.ndarray) -> krn.Tensor:
        """`operand`, of shape (n,), as a tensor of the type `name` on `device`."""
        there = krn.empty(operand.shape[0], dtype=getattr(T, name), device=device)
        copied[device](operand, there)
        return there

    def arguments(self, operands: Sequence[np.ndarray]) -> list[np.ndarray | int | float]:
        """The arguments of a launch in parameter order: a vector, the selector or the number for each slot.

        operands: one array of shape (n,) for each vector parameter, of that parameter's NumPy type."""
        vectors = iter(operands)
        numbers: dict[Role, int | float] = {Role.SELECTOR: SELECTOR, Role.NUMBER: NUMBER}
        return [
            next(vectors) if slot.role in (Role.TYPED, Role.FIXED) else numbers[slot.role]
            for slot in self.signature.slots
        ]

    def _result_types(self, device: krn.host.Device, operands: tuple[np.ndarray, ...]) -> tuple[str, ...]:
        """The type name of each result, read once a target from a captured kernel that only binds them."""
        key = (self.signature.name, self.label, device.target.arch)
        if key not in RESULT_TYPES:
            RESULT_TYPES[key] = self._captured_types(device, operands)
        return RESULT_TYPES[key]

    def _captured_types(self, device: krn.host.Device, operands: Sequence[np.ndarray]) -> tuple[str, ...]:
        probe = self._capture(None, device, self.arguments(tuple(operand[:1] for operand in operands)))
        found = {var.name: str(var.type) for var in probe.locals}
        return tuple(found[f"{RESULT}{index}"] for index in range(self.signature.results))

    def _program(self, device: krn.host.Device, operands: tuple[np.ndarray, ...]) -> tuple[Kernel, Lowered]:
        """The kernel of the cell and what the device's backend lowers it to: nothing is compiled or launched."""
        types = self._result_types(device, operands)
        outs = (np.zeros(1, self._numpy(name)) for name in types)
        kernel = self._capture(types, device, [*self.arguments(operands), *outs])
        try:
            return kernel, lowered(kernel, device.target)
        except TargetError as error:
            raise Refused(error.reason) from error
        except MethodNotImplemented as error:
            raise Refused(str(error)) from error

    def _capture(
        self, results: tuple[str, ...] | None, device: krn.host.Device, arguments: Sequence[np.ndarray | int | float]
    ) -> Kernel:
        """The IR of the kernel of `_module(results)` for a device, or `Refused` where it is refused."""
        try:
            return capture(vars(self._module(results))["cell"], *arguments, target=device)
        except TargetError as error:
            raise Refused(error.reason) from error
        except MethodNotImplemented as error:
            raise Refused(str(error)) from error
        except CaptureError as error:
            raise Refused(error.message.split("error: ")[-1]) from error

    @staticmethod
    def _numpy(name: str) -> type[np.generic] | np.dtype:
        return NUMPY.get(name) or BYTES.get(name, np.uint32)  # a packed word is 32 bits on the host

    def _module(self, results: tuple[str, ...] | None) -> ModuleType:
        """The module that holds the kernel `cell`.

        It is the probe that binds the results, or the kernel that stores them."""
        stem = f"cell_{self.signature.name}_{self.label}_{'probe' if results is None else '_'.join(results)}"
        name = f"krn_math_{stem}"
        if name in sys.modules:
            return sys.modules[name]
        path = self.directory / f"{stem}.py"
        path.write_text(self._source(results))
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"no loader for the generated kernel {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def _source(self, results: tuple[str, ...] | None) -> str:
        """The text of the kernel.

        `results` names the type of each output, and None binds each result to a local."""
        types = iter(self.operand_types())
        parameters, arguments, first = [], [], ""
        for slot in self.signature.slots:
            if slot.role in (Role.TYPED, Role.FIXED):
                parameters.append(f"{slot.name}: Vector[T.{next(types)}]")
                arguments.append(f"{slot.name}[i]")
                first = first or slot.name
            else:
                parameters.append(f"{slot.name}: {'int' if slot.role is Role.SELECTOR else 'float'}")
                arguments.append(slot.name)
        bound = ", ".join(f"{RESULT}{index}" for index in range(self.signature.results))
        arguments += [self.signature.mode] if self.signature.mode else []
        called = self.signature.function or self.signature.name
        # the probe binds each result twice: a literal bound once stays a literal, with no local to read a type from
        lines = [f"        {bound} = math.{called}({', '.join(arguments)})"] * (2 if results is None else 1)
        for index, name in enumerate(results or ()):
            parameters.append(f"out{index}: Vector[T.{name}]")
            lines.append(f"        out{index}[i] = {RESULT}{index}")
        return (
            "from krn import T, Vector, items, kernel, math\n\n\n@kernel\n"
            f"def cell({', '.join(parameters)}) -> None:\n    for i in items({first}.shape[0]):\n"
            + "\n".join(lines)
            + "\n"
        )


class Table:
    """Every public name of `krn.math` with its signature, in the order of `math.__all__`, and after a function
    with a mode a signature for each measured value of it."""

    @cached_property
    def by_name(self) -> dict[str, Signature]:
        return {signature.name: signature for signature in self.signatures}

    @cached_property
    def signatures(self) -> tuple[Signature, ...]:
        return tuple(signature for name in math.__all__ for signature in Signature.all_of(name))

    def cells(self, directory: Path) -> list[Cell]:
        """A cell for each function that has a signature and each number type, written under `directory`."""
        return [
            Cell(signature, label, directory)
            for signature in self.signatures
            if not signature.skipped
            for label in NUMPY
            if hasattr(T, label)
        ]
