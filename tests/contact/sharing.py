"""Random programs whose passes share elements: krn has to compute each as Python does, or to refuse it.

A program sets `out`, changes it in one or two loops over `items`, and may end with a statement or a loop that reads
what they left. Every number is an integer that wraps at 32 bits, so an answer is right or wrong and never near. A key
of `keys` may repeat and one of `order` does not, since a store at a place that memory gives is taken at its word: a
loop that stores at one stores nowhere else. `k` is a plain number that is never below 0 and `m` one that is never
above it."""

import json
import random
from pathlib import Path
from textwrap import indent

ARRAYS = "[rng.integers(-3, 9, n), rng.integers(0, n, n), rng.permutation(n), {least}, {most}]"
CHANGES = (
    "{at} += {value}",
    "{at} -= {value}",
    "{at} = {at} + {value}",
    "{at} = {value} + {at}",
    "{at} = max({at}, {value})",
    "{at} = min({value}, {at})",
    "{at} = {value} - {at}",
    "{at} |= {value}",
    "if {value} > {at}:\n    {at} = {value}",
    "if {value} > 2:\n    {at} += 1\nelse:\n    {at} -= {value}",
    "at = {place}\nout[at] = out[at] + {value}",
    "held = {at}\n{at} = held + {value}",
    "for j in range(3):\n    {at} += {value}",
    "for j in range(n):\n    if j < 4:\n        out[j] += {value}",
)
ENDS = (
    "",
    "",
    "out[0] += 5",
    "out[1] = out[0] + out[2]",
    "for i in items(n):\n    out[i] = out[i] * 2",
    "for i in range(1, n):\n    out[i] = out[i] % 50 + out[i - 1] % 50",
)
GIVEN = "order[i]"
OWN = ("i", "n - 1 - i", "i - 1", "i - 3", "(i + 3) % n", "i - k", "i + m")
SHARED = (
    "i // 2",
    "i % 7",
    "i // 3 * 2",
    "keys[i]",
    "keys[i] % 5",
    "0",
    "min(i, 9)",
    "i * 0 + 2",
    "k",
    "m",
    "i * k % n",
)
STARTS = ("", "for i in items(n):\n    out[i] = {value}", "out[:] = 1", "for i in items(n):\n    out[i] = -100")
STORE = "{at} = {value}"
VALUES = ("x[i]", "1", "i", "x[n - 1 - i]", "x[keys[i]]", "keys[i] + x[i]", "x[i] * 2 - i", "x[i + m]", "k * i - m")


def _change(chance: random.Random, *, is_given: bool) -> str:
    """One change of an element by a pass.

    is_given: whether the loop stores at places that memory gives."""
    form = chance.choice((*CHANGES, STORE, STORE))
    place = chance.choice(OWN * 3 + SHARED if form == STORE else (*OWN, GIVEN, *SHARED))
    if form == STORE:
        place = GIVEN if is_given else place.replace("keys[i]", "i")
    value = chance.choice((*VALUES, f"out[{chance.choice((*OWN, GIVEN))}]") if chance.random() < 0.3 else VALUES)
    return form.format(at=f"out[{place}]", place=place, value=value)


def _program(chance: random.Random) -> str:
    """The body of one program."""
    parts = ["n = x.shape[0]", chance.choice(STARTS).format(value=chance.choice(VALUES))]
    for _ in range(chance.choice((1, 1, 2))):
        count, is_given = chance.choice((1, 1, 1, 2, 3)), chance.random() < 0.2
        changes = "\n".join(_change(chance, is_given=is_given) for _ in range(count))
        parts.append(f"for i in {chance.choice(('items(x)', 'items(n)', 'range(n)'))}:\n{indent(changes, '    ')}")
    return "\n".join(part for part in (*parts, chance.choice(ENDS)) if part)


def written(file: Path, count: int, seed: int) -> Path:
    """`file`, filled with `count` random programs from `seed`."""
    chance = random.Random(seed)
    lines = [
        line
        for number in range(count)
        for line in (
            "[[computation]]",
            f'title = "random program {number} of seed {seed}"',
            'operands = { x = "n", keys = "n", order = "n", k = "", m = "" }',
            "sizes = [{ n = 5003 }]",
            f'make = "{ARRAYS.format(least=chance.choice((0, 1, 2, 5)), most=-chance.choice((0, 1, 4)))}"',
            'refused = ["alone"]',
            'result = "i32"',
            'shape = "x.shape[0]"',
            "[computation.programs]",
            f"alone = {json.dumps(_program(chance))}",
        )
    ]
    file.write_text("\n".join(lines) + "\n")
    return file
