import re

from ....compiler.ir import ascii_name

BARE = re.compile(r"[-a-zA-Z$._][-a-zA-Z$._0-9]*")


def llvm_name(name: str) -> str:
    """`name` in ASCII as LLVM spells it after its sigil: bare when LLVM reads it bare, and quoted otherwise."""
    name = ascii_name(name)
    if BARE.fullmatch(name):
        return name
    spelled = "".join(
        chr(byte) if 32 < byte < 127 and byte not in (34, 92) else f"\\{byte:02X}" for byte in name.encode()
    )
    return f'"{spelled}"'
