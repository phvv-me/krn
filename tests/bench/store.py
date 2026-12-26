"""The board store: a campaign's receipts as Parquet, one file a session, its manifest, and its private dataset."""

import json
import logging
import re
import tomllib
from annotationlib import get_annotations
from collections import Counter
from collections.abc import Iterator, Mapping
from enum import EnumType
from itertools import groupby
from pathlib import Path
from types import NoneType, UnionType
from typing import get_args, get_origin

import cyclopts
import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from .harness.src.kbench.records import Row, Session

APP = cyclopts.App(help=__doc__)
BENCH = Path(__file__).parent
DEVICES = tomllib.loads((BENCH / "leaderboard.toml").read_text())["devices"]
LOG = logging.getLogger(__name__)
PERSONAL = re.compile(r"/(?:Users|home|private|tmp|work)/|\b\d{1,3}(?:\.\d{1,3}){3}\b|\w@\w")
SESSION = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]+")
STORED = ("rows/**/*.parquet", "campaigns/*.toml")
FACETS = ("train", "family", "size_class", "dtype", "language", "package_sha256", "harness_sha")
PLACED = ("arch", "device", "language", "environment", "replicate")
KEY = ("structure", "folder", "example", "size_class", "dtype", *PLACED)
RENAMED = {"sparsity": "structure", "sparse_input": "structured_input"}
PRIVATE = {"machine", "cpu", "host_gpus", "error", "profile_artifact", "profile_unavailable", "tokens_unavailable"}
NUMBERS = {bool: pa.bool_(), int: pa.int64(), float: pa.float64()}


def _arrow(kind: type | UnionType) -> pa.DataType | None:
    """The column type of a row's field, None for a record."""
    plain = next(each for each in get_args(kind) if each is not NoneType) if isinstance(kind, UnionType) else kind
    if get_origin(plain) is tuple:
        item = _arrow(get_args(plain)[0])
        return None if item is None else pa.list_(item)
    return pa.string() if plain is str or isinstance(plain, EnumType) else NUMBERS.get(plain)


SCHEMA = pa.schema(
    [
        *(
            (name, column)
            for record in (Row, Session)
            for name, kind in get_annotations(record).items()
            if name not in PRIVATE and (column := _arrow(kind)) is not None
        ),
        *((name, pa.string()) for name in ("train", "family", "cache_flush")),
        ("schedule_ids", pa.list_(pa.string())),
    ]
)


def _families() -> dict[str, str]:
    """The family of each folder and of each problem in one, which keeps the name it had as a folder of its own."""
    found = {}
    for family, folders in tomllib.loads((BENCH / "families.toml").read_text())["family"].items():
        for folder in folders:
            problems = tomllib.loads((BENCH / folder / "common.toml").read_text()).get("problems", ())
            found |= dict.fromkeys((folder, *problems), family)
    return found


def _is_gpu(target: Mapping[str, str], gpu: str) -> bool:
    """Whether the board's device `target` is the GPU of that name."""
    listed = target["kind"] == "gpu" and re.search(target["gpu"], gpu, re.I)
    return bool(listed) and not ("exclude" in target and re.search(target["exclude"], gpu, re.I))


def _place(row: Mapping) -> str:
    """The board's name of the GPU a row ran on, else the row's architecture."""
    return next((name for name, target in DEVICES.items() if _is_gpu(target, row["gpu"] or "")), row["arch"])


def _rows(receipt: Path, train: str) -> Iterator[dict]:
    """The public columns of a session's rows. A receipt of a round up to December 26 has two of them under an old
    name. A row whose source changed under it, or a right one that no oracle judged, stops the store."""
    families = _families()
    for receipt_row in json.loads(receipt.read_text()):
        raw = {RENAMED.get(name, name): value for name, value in receipt_row.items()}
        if raw.get("source_changed") or not raw.get("session"):
            raise ValueError(f"{receipt.name}: a row needs a campaign and a source that stood still")
        if raw["status"] == "correct" and not (raw["oracle_status"] == "correct" and raw["harness_sha"]):
            raise ValueError(f"{receipt.name}: {raw['example']} is called correct by no oracle")
        family = families.get(raw["folder"]) or families[raw["example"]]
        schedules = raw.get("check_schedules") or ()
        own = {
            "train": train,
            "family": family,
            "cache_flush": (raw.get("harness") or {}).get("flush"),
            "schedule_ids": [each["schedule_id"] for each in schedules if each],
        }
        yield {name: ({**raw, **raw["session"], **own}).get(name) for name in SCHEMA.names}


@APP.command
def store(receipts: Path, root: Path, *, train: str) -> None:
    """Write `rows/place=<device>/campaign=<campaign>/<time>-<hash>.parquet` under `root` for every session.

    A file that exists already is refused, so a commit only adds files and hosts that commit at once never conflict.
    Its name leaves out the host that a receipt's name opens with.

    receipts: the folder of the campaign's JSON files, one a session as kbench writes them.
    root: the local copy of the dataset.
    train: the train that ran the campaign."""
    for receipt in sorted(path for path in receipts.rglob("*.json") if ".profiles" not in str(path.parent)):
        rows = sorted(_rows(receipt, train), key=_place)
        if len({tuple(row[name] for name in KEY) for row in rows}) != len(rows):
            raise ValueError(f"{receipt.name} holds one cell twice")
        session = "-".join(receipt.stem.split("-")[-2:])
        for place, group in groupby(rows, key=_place):
            target = root / "rows" / f"place={place}" / f"campaign={rows[0]['campaign']}" / f"{session}.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                pq.write_table(pa.Table.from_pylist(list(group), schema=SCHEMA), file, compression="zstd")
            LOG.info("%s", target.relative_to(root))


@APP.command
def settle(root: Path, campaign: str) -> None:
    """Write `campaigns/<campaign>.toml`: what the campaign's rows cover and how many each place has.

    root: the local copy of the dataset.
    campaign: a finished campaign, whose manifest must not exist yet."""
    tables, counts = [], Counter()
    for path in sorted(root.glob(f"rows/place=*/campaign={campaign}/*.parquet")):
        tables.append(pq.read_table(path, columns=list(FACETS), partitioning=None))
        counts[path.parts[-3].removeprefix("place=")] += len(tables[-1])
    rows = pa.concat_tables(tables)
    facets = {name: sorted(filter(None, rows[name].unique().to_pylist())) for name in FACETS}
    target = root / "campaigns" / f"{campaign}.toml"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as file:
        file.write(tomlkit.dumps({**facets, "rows": dict(sorted(counts.items()))}))
    LOG.info("%s: %d rows of %d places", target.relative_to(root), len(rows), len(counts))


def _check(path: Path) -> None:
    """Refuse a Parquet file whose name or text could tell a host, a path, an address or an e-mail."""
    if not SESSION.fullmatch(path.stem):
        raise ValueError(f"{path.name}: a session is named by its time and hash alone")
    table = pq.read_table(path, partitioning=None)
    for name, column in zip(table.column_names, table.columns, strict=True):
        found = column.unique().to_pylist() if pa.types.is_string(column.type) else []
        if leak := next((text for text in found if text and PERSONAL.search(text)), None):
            raise ValueError(f"{path.name}: {name} holds {leak!r}, which must not leave this machine")


def _held(api: HfApi, repo: str) -> set[str]:
    """The files of a private dataset."""
    try:
        private = api.dataset_info(repo).private
    except RepositoryNotFoundError as error:
        raise SystemExit(f"{repo} does not exist, or this token cannot see it") from error
    if not private:
        raise SystemExit(f"{repo} is public: rows go to a private dataset first")
    return set(api.list_repo_files(repo, repo_type="dataset"))


@APP.command
def create(repo: str) -> None:
    """Create the dataset, private, which takes a token that may write."""
    LOG.info("%s", HfApi().create_repo(repo, repo_type="dataset", private=True).repo_id)


@APP.command
def upload(root: Path, repo: str, *, send: bool = False) -> None:
    """Commit every file that the dataset lacks, and tag each campaign whose manifest is among them.

    root: the local copy of the dataset.
    repo: an existing private dataset. A public one is refused, since only its owner makes rows public.
    send: whether to commit. Without it the files are checked and listed."""
    api = HfApi()
    held = _held(api, repo)
    found = {path.relative_to(root).as_posix(): path for pattern in STORED for path in sorted(root.glob(pattern))}
    fresh = {name: path for name, path in found.items() if name not in held}
    for name, path in fresh.items():
        if path.suffix == ".parquet":
            _check(path)
        LOG.info("%s", name)
    LOG.info("%d of %d files are new", len(fresh), len(found))
    if send and fresh:
        added = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in fresh.items()]
        commit = api.create_commit(repo, added, commit_message=f"Add {len(added)} files", repo_type="dataset")
        for path in (path for name, path in fresh.items() if name.startswith("campaigns/")):
            api.create_tag(repo, tag=path.stem, revision=commit.oid, repo_type="dataset")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    APP()
