"""The `--all-cells` option of the math table: measure every cell on every device, not only the cells that changed.

It is a plugin and not a `conftest.py`, since the session refuses a conftest outside `tests/` (`tests/conftest.py`).
"""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--all-cells", action="store_true", help="measure every cell of the math table on every device")
