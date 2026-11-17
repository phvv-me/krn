"""The example acceptance contract: every example conforms to the mechanical rules, and the lint flags what it should.

The rules are in examples/README.md; `contract.py` enforces A2, A5 and A6 on every example, with no exceptions.
"""

from pathlib import Path

import pytest

from tests.conftest import EXAMPLE_ROOT

from .contract import scan, source_of

EXAMPLES = [*sorted(EXAMPLE_ROOT.glob("[0-9][0-9][0-9]_*.py")), *sorted(EXAMPLE_ROOT.glob("[0-9][0-9][0-9]_*.ipynb"))]


def key(example: Path) -> str:
    """The `<topic>/<file>` name an example is listed by, such as `configuration/03_settings.py`."""
    return f"{example.parent.name}/{example.name}"


@pytest.mark.parametrize("example", EXAMPLES, ids=key)
def test_the_example_follows_the_contract(example: Path) -> None:
    violations = scan(source_of(example), example)
    assert not violations, "\n".join(f"{v.line}: {v.rule} {v.message}" for v in violations)


CONFORMING = """\
import logging

import numpy as np

from krn import T, Vector, kernel


@kernel
def double(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x[0] * 2


def main() -> None:
    x = np.arange(3, dtype=np.float32)
    np.testing.assert_array_equal(x * 2, x + x)
    logging.info("doubled: %s", (x * 2).tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
"""

NO_ASSERTION = """\
import logging

import numpy as np


def main() -> None:
    x = np.arange(3, dtype=np.float32)
    logging.info("doubled: %s", (x * 2).tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
"""

LOGGED_COMPARISON = """\
import logging

import numpy as np


def main() -> None:
    x = np.arange(3, dtype=np.float32)
    assert x.shape == (3,)
    logging.info("matches: %s", bool(np.allclose(x * 2, x + x)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
"""

SILENT = """\
import logging

import numpy as np


def main() -> None:
    x = np.arange(3, dtype=np.float32)
    assert (x * 2 == x + x).all()
    logging.info("doubled: %s", (x * 2).tolist())


if __name__ == "__main__":
    main()
"""

BROAD_EXCEPT = """\
import logging

import numpy as np


def main() -> None:
    x = np.arange(3, dtype=np.float32)
    assert (x * 2 == x + x).all()
    try:
        np.testing.assert_array_equal(x[2], 4)
    except Exception:
        logging.error("the check failed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
"""


def line_of(source: str, marker: str) -> int:
    """The 1-based line of the first line of `source` that holds `marker`; the empty marker is line 1."""
    return 1 if not marker else next(n for n, text in enumerate(source.splitlines(), 1) if marker in text)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(CONFORMING, [], id="conforming"),
        pytest.param(NO_ASSERTION, [("A2", "", "no assertion")], id="no-assertion"),
        pytest.param(
            LOGGED_COMPARISON,
            [("A2", "np.allclose", "bool(np.allclose(...))")],
            id="logged-comparison",
        ),
        pytest.param(SILENT, [("A5", "if __name__", "logs but never calls logging.basicConfig")], id="silent"),
        pytest.param(BROAD_EXCEPT, [("A6", "except Exception", "except Exception")], id="broad-except"),
    ],
)
def test_the_lint_flags_each_fixture_at_its_line(source: str, expected: list[tuple[str, str, str]]) -> None:
    found = scan(source, Path("fixture.py"))
    assert [(v.rule, v.line) for v in found] == [(rule, line_of(source, marker)) for rule, marker, _ in expected]
    assert all(fragment in v.message for v, (_, _, fragment) in zip(found, expected, strict=True))
