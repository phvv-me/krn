"""Writes one A/B's Mainboard batch to stdout, the local device's command in a comment at its top.

The batch has a job a host of devices.toml, the local one aside (the Mac is no dispatch target), each running run.sh
for its devices one after another and fetching `evidence/bench/ab/<name>/<host>`.

argv: the A/B's name, its rounds, side a and side b (as run.sh takes them), then the devices to leave out, by name.
"""

import logging
import sys
import tomllib
from collections.abc import Container
from dataclasses import dataclass
from pathlib import Path

DEVICES = Path(__file__).with_name("devices.toml")
WALLTIME = "03:00:00"
PBS_WALLTIME = "00:30:00"  # debug-mig's cap


@dataclass(frozen=True, kw_only=True)
class Device:
    """A device of devices.toml; see its comments."""

    name: str
    host: str
    select: str = ""
    kind: str = "gpu"
    queue: str = ""
    mem_gb: int = 0
    required: bool = True

    def run(self, ab: str, rounds: int, a: str, b: str) -> str:
        """The shell command that runs this device's side of `ab`, from krn/krn.py."""
        out = f"$PWD/evidence/bench/ab/{ab}/{self.host}/{self.name}"
        return f"env {self.select} sh tests/hardware/ab/run.sh {out} {self.name} {self.kind} {rounds} {a} {b}"


def main(ab: str, rounds: int, a: str, b: str, left_out: Container[str]) -> str:
    devices = [Device(**entry) for entry in tomllib.loads(DEVICES.read_text())["devices"]]
    hosts: dict[str, list[Device]] = {}
    for device in devices:
        if device.name not in left_out:
            hosts.setdefault(device.host, []).append(device)
    local = hosts.pop("local", [])
    lines = [f"# local, in the background: cd krn/krn.py && {device.run(ab, rounds, a, b)}" for device in local]
    lines += [f'name = "krn-ab-{ab}"', ""]
    for host, held in hosts.items():
        runs = "; ".join(device.run(ab, rounds, a, b) for device in held)
        pbs = [f'queue = "{held[0].queue}"', f"mem_gb = {held[0].mem_gb}"] if held[0].queue else []
        lines += ["[[jobs]]", f'name = "krn-ab-{ab}-{host}"', f'target = "{host}"', 'env = "krn"', *pbs]
        lines += [
            f'walltime = "{PBS_WALLTIME if pbs else WALLTIME}"',
            f'fetch = "krn/krn.py/evidence/bench/ab/{ab}/{host}"',
        ]
        lines += [f"command = '''sh -c 'cd krn/krn.py && {runs}' '''", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    logging.info(main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], set(sys.argv[5:])))
