"""Write a campaign's receipts in the board store's layout, one Parquet file a session, and upload nothing."""

import logging
import re
import tomllib
from collections.abc import Mapping
from itertools import groupby
from pathlib import Path

import cyclopts
import pyarrow.parquet as pq

from .snapshot import observations, recorded_table

APP = cyclopts.App(help=__doc__)
DEVICES = tomllib.loads(Path(__file__).with_name("leaderboard.toml").read_text())["devices"]
LOG = logging.getLogger(__name__)


def _is_gpu(target: Mapping[str, str], gpu: str) -> bool:
    """Whether the board's device `target` is the GPU of that name."""
    listed = target["kind"] == "gpu" and re.search(target["gpu"], gpu, re.I)
    return bool(listed) and not ("exclude" in target and re.search(target["exclude"], gpu, re.I))


def _place(row: Mapping) -> str:
    """The board's name of the GPU a row ran on, else the row's architecture."""
    return next((name for name, target in DEVICES.items() if _is_gpu(target, row["gpu"] or "")), row["arch"])


@APP.default
def store(receipts: Path, root: Path, *, train: str) -> None:
    """Write `rows/place=<device>/campaign=<campaign>/<time>-<hash>.parquet` under `root` for every session.

    A file that exists already is refused, so a commit only adds files and hosts that commit at once never conflict.
    Its name leaves out the host that a receipt's name opens with.

    receipts: the folder of the campaign's JSON files, one a session as kbench writes them.
    root: the local copy of the dataset.
    train: the train that ran the campaign."""
    for receipt in sorted(receipts.rglob("*.json")):
        rows = sorted(observations(receipt, train), key=_place)
        session = "-".join(receipt.stem.split("-")[-2:])
        for place, group in groupby(rows, key=_place):
            target = root / "rows" / f"place={place}" / f"campaign={rows[0]['campaign']}" / f"{session}.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                pq.write_table(recorded_table(list(group))[1], file, compression="zstd")
            LOG.info("%s", target.relative_to(root))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    APP()
