"""Send a local copy of the board store to its private Hugging Face dataset, only ever adding files."""

import logging
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import cyclopts
import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

APP = cyclopts.App(help=__doc__)
FACETS = ("train", "family", "size_class", "dtype", "language", "package_sha256", "harness_sha")
LOG = logging.getLogger(__name__)
PERSONAL = re.compile(r"/(?:Users|home|private|tmp|work)/|\b\d{1,3}(?:\.\d{1,3}){3}\b|\w@\w")
SESSION = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]+")
STORED = ("rows/**/*.parquet", "campaigns/*.toml")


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


def _send(api: HfApi, repo: str, fresh: Mapping[str, Path]) -> None:
    """Commit the files, then tag each campaign whose manifest is among them."""
    added = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in fresh.items()]
    commit = api.create_commit(repo, added, commit_message=f"Add {len(added)} files", repo_type="dataset")
    for path in (path for name, path in fresh.items() if name.startswith("campaigns/")):
        api.create_tag(repo, tag=path.stem, revision=commit.oid, repo_type="dataset")


@APP.command
def create(repo: str) -> None:
    """Create the dataset, private, which takes a token that may write."""
    LOG.info("%s", HfApi().create_repo(repo, repo_type="dataset", private=True).repo_id)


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
        _send(api, repo, fresh)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    APP()
