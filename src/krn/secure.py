from secrets import token_bytes
from typing import Literal

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


def random_bytes(size: int, *, algorithm: Literal["chacha20", "aes-ctr"] = "chacha20") -> bytes:
    """Generate host bytes with a fresh OS-generated key and nonce per call. Requires the `secure` extra."""
    if size < 0:
        raise ValueError("size must be nonnegative")
    match algorithm:
        case "chacha20":
            if size > (1 << 32) * 64:
                raise OverflowError("one ChaCha20 stream holds at most 2**32 blocks of 64 bytes")
            cipher = Cipher(algorithms.ChaCha20(token_bytes(32), bytes(4) + token_bytes(12)), mode=None)
        case "aes-ctr":
            cipher = Cipher(algorithms.AES256(token_bytes(32)), modes.CTR(token_bytes(8) + bytes(8)))
        case _:
            raise ValueError(f"unknown secure random algorithm {algorithm!r}")
    stream = cipher.encryptor()
    return stream.update(bytes(size)) + stream.finalize()
