"""Cache division of the kernel language: what krn keeps between launches and between processes, and how much.

`krn.configure(cache=krn.Cache(...))` sets where and how much (`dir`, `disk`, `disk_bytes`, `device_bytes`),
a `Resident` keeps a table on each device that reads it, and `usage` reports every cache in entries and bytes."""

from .enums import Tier as Tier
from .ledger import clear as clear
from .resident import Resident as Resident
from .tuning import TuningDb as TuningDb
from .usage import Usage as Usage
from .usage import usage as usage
