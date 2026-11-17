"""The spelling of a name in LLVM text. A user's name is any Python identifier, which may be non-ASCII, so a name LLVM
does not read bare is printed quoted, with each byte outside printable ASCII and each quote or backslash escaped."""

import re

BARE = re.compile(r"[-a-zA-Z$._][-a-zA-Z$._0-9]*")


def llvm_name(name: str) -> str:
    """`name` as LLVM spells it after its sigil: bare when LLVM reads it bare, and quoted otherwise."""
    if BARE.fullmatch(name):
        return name
    spelled = "".join(
        chr(byte) if 32 < byte < 127 and byte not in (34, 92) else f"\\{byte:02X}" for byte in name.encode()
    )
    return f'"{spelled}"'
