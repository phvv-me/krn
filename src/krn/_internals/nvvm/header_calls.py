from .function import Function

HEADER_PREFIX = "header."
SYMBOL = "krn_h"
OPERAND, RESULT = "krn.wide.operand", "krn.wide.result"


def symbol(row: str) -> str:
    """The symbol of the printed name `row`: its header, C++ type and function, each after its length, so that
    `header.cuda_fp16.__half.hexp` is `krn_h9cuda_fp166__half4hexp` and reads back without a table."""
    return SYMBOL + "".join(f"{len(part)}{part}" for part in row.removeprefix(HEADER_PREFIX).split("."))


def named(symbol: str) -> tuple[str, str, str]:
    """The header, the C++ type and the function a symbol of `symbol()` names."""
    rest, parts = symbol.removeprefix(SYMBOL), []
    while rest:
        digits = len(rest) - len(rest.lstrip("0123456789"))
        size = int(rest[:digits])
        parts.append(rest[digits : digits + size])
        rest = rest[digits + size :]
    header, kind, function = parts
    return header, kind, function


def printed(function: Function, row: str, llvm_type: str, width: int, operand: str) -> str:
    """The header function `row` of one value of `width` bits, an `llvm_type` value: its bits go to the symbol in
    an integer of that width and come back. A value of more than 64 bits goes by the address of a stack slot and
    comes back in another, since no integer of the link carries it."""
    if width > 64:
        function.local(OPERAND, llvm_type)
        function.local(RESULT, llvm_type)
        function.store(OPERAND, operand)
        pointer = function.dialect.stack_pointer(llvm_type)
        function.invoke(symbol(row), "void", ((pointer, function.slot(OPERAND)), (pointer, function.slot(RESULT))))
        return function.load(RESULT)
    carrier = f"i{width}"
    bits = function.compute(f"bitcast {llvm_type} {operand} to {carrier}")
    result = function.invoke(symbol(row), carrier, ((carrier, bits),))
    return function.compute(f"bitcast {carrier} {result} to {llvm_type}")
