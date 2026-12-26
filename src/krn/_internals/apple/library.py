from hashlib import sha256
from struct import pack

from ..il.llvm.dialect import AIR_MACOS, AIR_VERSION, METAL_VERSION

END = b"ENDT"
EXECUTABLE = 0
FORMAT = (2, 9)
KERNEL = b"\x02"
MACOS = 0x81
MAGIC = b"MTLB"
MAC_PLATFORM = 0x8001
NOTHING = pack("<I", len(END)) + END
OFFSETS = 3
START = 88


def packed(name: str, bitcode: bytes) -> bytes:
    """The Metal library of one kernel, `name`: the bytes Apple's `metallib` writes for its `bitcode`.

    Written here, since the tool's process alone takes 13 to 18 ms on an M4 Pro, more than half of the compile of a
    small kernel (docs/studies/compile-targets)."""
    entry = b"".join(
        (
            _field(b"NAME", name.encode() + b"\0"),
            _field(b"TYPE", KERNEL),
            _field(b"HASH", sha256(bitcode).digest()),
            _field(b"MDSZ", pack("<Q", len(bitcode))),
            _field(b"OFFT", bytes(8 * OFFSETS)),
            _field(b"VERS", pack("<4H", *AIR_VERSION[:2], *METAL_VERSION[:2])),
            END,
        )
    )
    functions = pack("<I", 4 + len(entry)) + entry
    public = START + 4 + len(functions) + len(END)
    private = public + len(NOTHING)
    code = private + len(NOTHING)
    parts = (START, len(functions), public, len(NOTHING), private, len(NOTHING), code, len(bitcode))
    head = pack("<4s3HBBHBB", MAGIC, MAC_PLATFORM, *FORMAT, EXECUTABLE, MACOS, *AIR_MACOS)
    sizes = pack("<9Q", code + len(bitcode), *parts)
    return head + sizes + pack("<I", 1) + functions + END + NOTHING + NOTHING + bitcode


def _field(tag: bytes, payload: bytes) -> bytes:
    """One tagged field of a function's entry."""
    return tag + pack("<H", len(payload)) + payload
