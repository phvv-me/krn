"""A pytest plugin that has an architecture follow a relative's schedule rules for one kbench session.

`-p tests.hardware.adopt_plugin` with `ADOPT_ARCH` naming the adopting architecture and `ADOPT_RULES` the relative.
kbench loads no conftest, so the table is set as the plugin is imported."""

import os

from krn.facts import constants

from .constants import OPERATIONS

FOLLOWED = {os.environ["ADOPT_ARCH"]: os.environ["ADOPT_RULES"]}
constants.ADOPTED = {operation: FOLLOWED for operation in OPERATIONS}
