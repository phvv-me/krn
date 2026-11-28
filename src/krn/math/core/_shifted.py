from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.integer import i32, u64


@kernel
def _shifted(value: u64, places: i32) -> u64:
    """`value` times 2**places with the bits past either end dropped; 64 places or more either way leave zero."""
    up = math.min(math.max(places, places * 0), places * 0 + 63).to(u64)
    down = math.min(math.max(-places, places * 0), places * 0 + 63).to(u64)
    moved = value << up if places >= 0 else value >> down
    return value * 0 if (places > 63) or (places < -63) else moved
