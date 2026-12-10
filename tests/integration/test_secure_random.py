from typing import Literal

import pytest


@pytest.mark.parametrize("algorithm", ["chacha20", "aes-ctr"])
def test_secure_random_bytes_use_fresh_streams(algorithm: Literal["chacha20", "aes-ctr"]) -> None:
    pytest.importorskip("cryptography")
    from krn.secure import random_bytes

    assert random_bytes(0, algorithm=algorithm) == b""
    first = random_bytes(65, algorithm=algorithm)
    assert len(first) == 65
    assert first != random_bytes(65, algorithm=algorithm)
    with pytest.raises(ValueError, match="nonnegative"):
        random_bytes(-1, algorithm=algorithm)


def test_chacha20_rejects_counter_exhaustion_before_allocation() -> None:
    pytest.importorskip("cryptography")
    from krn.secure import random_bytes

    with pytest.raises(OverflowError, match="blocks"):
        random_bytes((1 << 38) + 1)
